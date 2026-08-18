from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass(frozen=True)
class Obstacle:
    center: np.ndarray
    radius: float


@dataclass(frozen=True)
class Scenario:
    starts: np.ndarray          # (N, 2)
    goals: np.ndarray           # (N, 2)
    obstacles: List[Obstacle]
    world_bounds: Tuple[float, float, float, float] = (-1.0, 13.0, -4.0, 9.0)
    name: str = "scenario"


def demo_scenario() -> Scenario:
    """A deterministic formation-flight scenario used by demo.py."""
    starts = np.array([
        [0.0, 0.0],
        [0.0, 3.2],
        [0.0, 6.1],
        [1.5, -2.1],
    ], dtype=float)

    # Diamond-ish formation around x ~= 11.
    goals = np.array([
        [11.2, 2.0],
        [10.0, 3.2],
        [11.2, 4.4],
        [12.4, 3.2],
    ], dtype=float)

    obstacles = [
        Obstacle(np.array([4.0, 2.1]), 1.05),
        Obstacle(np.array([6.9, 4.6]), 1.15),
        Obstacle(np.array([8.4, 0.7]), 0.90),
    ]

    return Scenario(starts=starts, goals=goals, obstacles=obstacles, name="formation_demo")


def _point_clear(point: np.ndarray, obstacles: List[Obstacle], margin: float = 0.8) -> bool:
    for obs in obstacles:
        if np.linalg.norm(point - obs.center) <= obs.radius + margin:
            return False
    return True


def random_scenario(
    rng: np.random.Generator,
    n_agents: int = 4,
    n_obstacles: int = 3,
    x_span: Tuple[float, float] = (0.0, 12.0),
    y_span: Tuple[float, float] = (-3.0, 7.0),
) -> Scenario:
    """Generate a randomized left-to-right multi-UAV scenario.

    Starts and goals are deliberately separated in x so that all agents must traverse
    the workspace. Obstacles are rejected if they overlap start/goal points.
    """
    x0, x1 = x_span
    y0, y1 = y_span

    start_ys = np.linspace(y0 + 0.7, y1 - 0.7, n_agents)
    start_ys += rng.normal(0.0, 0.35, size=n_agents)
    starts = np.column_stack([
        rng.uniform(x0, x0 + 1.0, size=n_agents),
        start_ys,
    ])

    # Make a compact target formation around a random vertical center.
    center_y = rng.uniform(y0 + 2.2, y1 - 2.2)
    angles = np.linspace(0, 2 * np.pi, n_agents, endpoint=False)
    formation_radius = rng.uniform(1.0, 1.5)
    offsets = np.column_stack([np.cos(angles), np.sin(angles)]) * formation_radius
    # Match low-starting agents to low goal slots (and high to high) so the
    # straight-line baseline is not artificially doomed by forced path crossings.
    offsets = offsets[np.argsort(offsets[:, 1])]
    goals = offsets + np.array([x1 - 0.6, center_y])

    obstacles: List[Obstacle] = []
    attempts = 0
    while len(obstacles) < n_obstacles and attempts < 300:
        attempts += 1
        radius = float(rng.uniform(0.6, 1.15))
        center = np.array([
            rng.uniform(x0 + 2.6, x1 - 2.5),
            rng.uniform(y0 + 0.5, y1 - 0.5),
        ])
        candidate = Obstacle(center, radius)

        if any(np.linalg.norm(p - center) <= radius + 1.0 for p in np.vstack([starts, goals])):
            continue
        if any(np.linalg.norm(center - o.center) <= radius + o.radius + 0.6 for o in obstacles):
            continue
        obstacles.append(candidate)

    return Scenario(
        starts=starts,
        goals=goals,
        obstacles=obstacles,
        world_bounds=(x0 - 1.0, x1 + 1.0, y0 - 1.0, y1 + 1.0),
        name="random",
    )
