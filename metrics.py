from __future__ import annotations

from typing import Dict, Iterable
import numpy as np

from scenarios import Obstacle
from planner import evaluate_feasibility


def path_length(trajectories: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(trajectories, axis=1), axis=2)))


def smoothness_cost(trajectories: np.ndarray) -> float:
    a = trajectories[:, 2:, :] - 2.0 * trajectories[:, 1:-1, :] + trajectories[:, :-2, :]
    return float(np.sum(a * a))


def formation_rmse(trajectories: np.ndarray, goals: np.ndarray) -> float:
    goal_offsets = goals - goals.mean(axis=0, keepdims=True)
    centroid = trajectories.mean(axis=0)
    actual_offsets = np.transpose(trajectories, (1, 0, 2)) - centroid[:, None, :]
    error = actual_offsets - goal_offsets[None, :, :]
    return float(np.sqrt(np.mean(error * error)))


def compute_metrics(
    trajectories: np.ndarray,
    goals: np.ndarray,
    obstacles: Iterable[Obstacle],
    min_separation: float,
    obstacle_clearance: float,
) -> Dict[str, float | bool]:
    safety = evaluate_feasibility(
        trajectories,
        obstacles,
        min_separation=min_separation,
        obstacle_clearance=obstacle_clearance,
    )
    return {
        **safety,
        "path_length": path_length(trajectories),
        "smoothness": smoothness_cost(trajectories),
        "formation_rmse": formation_rmse(trajectories, goals),
    }
