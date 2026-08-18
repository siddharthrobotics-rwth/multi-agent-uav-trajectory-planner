from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from scenarios import Obstacle


@dataclass
class PlannerConfig:
    n_steps: int = 24
    min_separation: float = 0.85
    obstacle_clearance: float = 0.35
    max_step: float = 1.20

    # Objective weights
    w_path: float = 1.0
    w_smooth: float = 7.0
    w_formation: float = 1.8
    w_obstacle: float = 180.0
    w_collision: float = 220.0
    w_speed: float = 50.0

    # Numerical optimization
    maxiter: int = 320
    ftol: float = 1e-8


@dataclass
class PlanResult:
    trajectories: np.ndarray   # (N, T, 2)
    success: bool
    optimizer_success: bool
    message: str
    solve_time_s: float
    objective: float
    iterations: int


def straight_line_trajectories(starts: np.ndarray, goals: np.ndarray, n_steps: int) -> np.ndarray:
    alpha = np.linspace(0.0, 1.0, n_steps)[None, :, None]
    return starts[:, None, :] * (1.0 - alpha) + goals[:, None, :] * alpha


def _soft_hinge(x: np.ndarray, sharpness: float = 18.0) -> np.ndarray:
    """Smooth approximation of max(0, x), stable for large values."""
    z = sharpness * x
    return np.logaddexp(0.0, z) / sharpness


def _desired_relative_offsets(starts: np.ndarray, goals: np.ndarray, n_steps: int) -> np.ndarray:
    """Return desired agent offsets relative to the team centroid over time.

    Interpolating start offsets toward goal offsets makes the formation term useful
    even when agents begin scattered but should converge into a final formation.
    Shape: (T, N, 2)
    """
    start_offsets = starts - starts.mean(axis=0, keepdims=True)
    goal_offsets = goals - goals.mean(axis=0, keepdims=True)
    a = np.linspace(0.0, 1.0, n_steps)[:, None, None]
    return (1.0 - a) * start_offsets[None, :, :] + a * goal_offsets[None, :, :]


def _pack_internal(traj: np.ndarray) -> np.ndarray:
    return traj[:, 1:-1, :].reshape(-1)


def _unpack_internal(x: np.ndarray, starts: np.ndarray, goals: np.ndarray, n_steps: int) -> np.ndarray:
    n_agents = starts.shape[0]
    traj = np.empty((n_agents, n_steps, 2), dtype=float)
    traj[:, 0, :] = starts
    traj[:, -1, :] = goals
    traj[:, 1:-1, :] = x.reshape(n_agents, n_steps - 2, 2)
    return traj


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Stable sigmoid for barrier derivatives.
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _objective_and_grad(
    x: np.ndarray,
    starts: np.ndarray,
    goals: np.ndarray,
    obstacles: List[Obstacle],
    cfg: PlannerConfig,
    desired_offsets: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Return objective and analytic gradient for L-BFGS-B.

    Using an analytic gradient keeps randomized benchmarking practical and also
    makes the optimization mechanics explicit rather than hiding them behind
    numerical finite differences.
    """
    traj = _unpack_internal(x, starts, goals, cfg.n_steps)
    grad = np.zeros_like(traj)

    # Path/control effort: sum ||p[t+1] - p[t]||^2.
    delta = np.diff(traj, axis=1)
    step_sq = np.sum(delta * delta, axis=2)
    path_cost = float(np.sum(step_sq))
    path_grad = np.zeros_like(traj)
    path_grad[:, :-1, :] -= 2.0 * delta
    path_grad[:, 1:, :] += 2.0 * delta
    grad += cfg.w_path * path_grad

    # Smoothness: squared discrete acceleration.
    accel = traj[:, 2:, :] - 2.0 * traj[:, 1:-1, :] + traj[:, :-2, :]
    smooth_cost = float(np.sum(accel * accel))
    smooth_grad = np.zeros_like(traj)
    smooth_grad[:, :-2, :] += 2.0 * accel
    smooth_grad[:, 1:-1, :] -= 4.0 * accel
    smooth_grad[:, 2:, :] += 2.0 * accel
    grad += cfg.w_smooth * smooth_grad

    # Formation tracking relative to fleet centroid. Because desired offsets are
    # centered, the centroid projection cancels and dJ/dp_i = 2 * error_i.
    centroid = traj.mean(axis=0)
    actual_offsets = np.transpose(traj, (1, 0, 2)) - centroid[:, None, :]
    formation_error = actual_offsets - desired_offsets
    formation_cost = float(np.sum(formation_error * formation_error))
    formation_grad = 2.0 * np.transpose(formation_error, (1, 0, 2))
    grad += cfg.w_formation * formation_grad

    obstacle_cost = 0.0
    obstacle_grad = np.zeros_like(traj)
    sharpness = 18.0
    for obs in obstacles:
        vec = traj - obs.center[None, None, :]
        dist = np.linalg.norm(vec, axis=2)
        safe_dist = np.maximum(dist, 1e-9)
        clearance = obs.radius + cfg.obstacle_clearance
        z = sharpness * (clearance - dist)
        hinge = np.logaddexp(0.0, z) / sharpness
        sigma = _sigmoid(z)
        obstacle_cost += float(np.sum(hinge * hinge))
        coeff = (-2.0 * hinge * sigma / safe_dist)[:, :, None]
        obstacle_grad += coeff * vec
    grad += cfg.w_obstacle * obstacle_grad

    collision_cost = 0.0
    collision_grad = np.zeros_like(traj)
    n_agents = traj.shape[0]
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            vec = traj[i] - traj[j]
            dist = np.linalg.norm(vec, axis=1)
            safe_dist = np.maximum(dist, 1e-9)
            z = sharpness * (cfg.min_separation - dist)
            hinge = np.logaddexp(0.0, z) / sharpness
            sigma = _sigmoid(z)
            collision_cost += float(np.sum(hinge * hinge))
            pair_grad = (-2.0 * hinge * sigma / safe_dist)[:, None] * vec
            collision_grad[i] += pair_grad
            collision_grad[j] -= pair_grad
    grad += cfg.w_collision * collision_grad

    # Maximum waypoint-to-waypoint step length.
    step_len = np.sqrt(step_sq + 1e-12)
    z = sharpness * (step_len - cfg.max_step)
    hinge = np.logaddexp(0.0, z) / sharpness
    sigma = _sigmoid(z)
    speed_cost = float(np.sum(hinge * hinge))
    coeff = (2.0 * hinge * sigma / np.maximum(step_len, 1e-9))[:, :, None]
    delta_grad = coeff * delta
    speed_grad = np.zeros_like(traj)
    speed_grad[:, :-1, :] -= delta_grad
    speed_grad[:, 1:, :] += delta_grad
    grad += cfg.w_speed * speed_grad

    objective = float(
        cfg.w_path * path_cost
        + cfg.w_smooth * smooth_cost
        + cfg.w_formation * formation_cost
        + cfg.w_obstacle * obstacle_cost
        + cfg.w_collision * collision_cost
        + cfg.w_speed * speed_cost
    )

    internal_grad = grad[:, 1:-1, :].reshape(-1)
    return objective, internal_grad


def evaluate_feasibility(
    trajectories: np.ndarray,
    obstacles: Iterable[Obstacle],
    min_separation: float,
    obstacle_clearance: float,
    tolerance: float = 0.03,
) -> Dict[str, float | bool]:
    min_pair = np.inf
    n_agents = trajectories.shape[0]
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            d = np.linalg.norm(trajectories[i] - trajectories[j], axis=1)
            min_pair = min(min_pair, float(np.min(d)))

    min_obs_clearance = np.inf
    for obs in obstacles:
        d = np.linalg.norm(trajectories - obs.center[None, None, :], axis=2) - obs.radius
        min_obs_clearance = min(min_obs_clearance, float(np.min(d)))

    pair_ok = bool(min_pair >= min_separation - tolerance)
    obstacle_ok = bool(min_obs_clearance >= obstacle_clearance - tolerance)
    return {
        "feasible": pair_ok and obstacle_ok,
        "min_pair_distance": float(min_pair),
        "min_obstacle_clearance": float(min_obs_clearance),
        "pairwise_safe": pair_ok,
        "obstacle_safe": obstacle_ok,
    }


def plan_trajectories(
    starts: np.ndarray,
    goals: np.ndarray,
    obstacles: List[Obstacle],
    cfg: Optional[PlannerConfig] = None,
    initial_guess: Optional[np.ndarray] = None,
) -> PlanResult:
    cfg = cfg or PlannerConfig()
    starts = np.asarray(starts, dtype=float)
    goals = np.asarray(goals, dtype=float)

    if starts.shape != goals.shape or starts.ndim != 2 or starts.shape[1] != 2:
        raise ValueError("starts and goals must both have shape (N, 2)")

    if initial_guess is None:
        initial_guess = straight_line_trajectories(starts, goals, cfg.n_steps)
    elif initial_guess.shape != (starts.shape[0], cfg.n_steps, 2):
        raise ValueError("initial_guess must have shape (N, cfg.n_steps, 2)")

    desired_offsets = _desired_relative_offsets(starts, goals, cfg.n_steps)
    x0 = _pack_internal(initial_guess)

    # Loose world-independent bounds prevent the numerical optimizer from wandering
    # to absurd coordinates without over-constraining legitimate detours.
    all_points = np.vstack([starts, goals] + [o.center[None, :] for o in obstacles]) if obstacles else np.vstack([starts, goals])
    lo = all_points.min(axis=0) - 5.0
    hi = all_points.max(axis=0) + 5.0
    bounds = [(lo[k % 2], hi[k % 2]) for k in range(x0.size)]

    t0 = perf_counter()
    res = minimize(
        _objective_and_grad,
        x0,
        args=(starts, goals, obstacles, cfg, desired_offsets),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": cfg.maxiter, "ftol": cfg.ftol, "maxls": 35},
    )
    solve_time = perf_counter() - t0

    traj = _unpack_internal(res.x, starts, goals, cfg.n_steps)
    feasibility = evaluate_feasibility(
        traj,
        obstacles,
        cfg.min_separation,
        cfg.obstacle_clearance,
    )

    return PlanResult(
        trajectories=traj,
        success=bool(feasibility["feasible"]),
        optimizer_success=bool(res.success),
        message=str(res.message),
        solve_time_s=float(solve_time),
        objective=float(res.fun),
        iterations=int(getattr(res, "nit", 0)),
    )


def replan_after_disturbance(
    nominal: np.ndarray,
    goals: np.ndarray,
    obstacles: List[Obstacle],
    disturbance_agent: int = 1,
    disturbance_step: Optional[int] = None,
    disturbance: Tuple[float, float] = (0.0, -1.25),
    cfg: Optional[PlannerConfig] = None,
) -> Tuple[np.ndarray, PlanResult, int]:
    """Apply a position disturbance mid-flight and replan the remaining horizon."""
    cfg = cfg or PlannerConfig(n_steps=nominal.shape[1])
    T = nominal.shape[1]
    if disturbance_step is None:
        disturbance_step = T // 2
    if not (1 <= disturbance_step < T - 2):
        raise ValueError("disturbance_step must leave at least two steps to replan")

    current = nominal[:, disturbance_step, :].copy()
    current[disturbance_agent] += np.asarray(disturbance, dtype=float)

    remaining_steps = T - disturbance_step
    local_cfg = replace(cfg, n_steps=remaining_steps)

    # Use the nominal tail as an informed warm start, shifted so disturbed agent begins
    # at its actual displaced position.
    guess = nominal[:, disturbance_step:, :].copy()
    for i in range(guess.shape[0]):
        shift = current[i] - guess[i, 0]
        fade = np.linspace(1.0, 0.0, remaining_steps)[:, None]
        guess[i] += fade * shift
    guess[:, 0, :] = current
    guess[:, -1, :] = goals

    replanned = plan_trajectories(current, goals, obstacles, local_cfg, initial_guess=guess)

    combined = nominal.copy()
    combined[:, disturbance_step:, :] = replanned.trajectories
    return combined, replanned, disturbance_step
