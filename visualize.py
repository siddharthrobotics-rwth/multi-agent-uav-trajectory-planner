from __future__ import annotations

from pathlib import Path
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from scenarios import Scenario


def _set_world(ax, scenario: Scenario) -> None:
    xmin, xmax, ymin, ymax = scenario.world_bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.25)

    for obs in scenario.obstacles:
        ax.add_patch(Circle(obs.center, obs.radius, alpha=0.35))
        ax.add_patch(Circle(obs.center, obs.radius + 0.35, fill=False, linestyle="--", alpha=0.45))


def plot_trajectories(
    scenario: Scenario,
    trajectories: np.ndarray,
    output_path: str | Path,
    title: str = "Multi-Agent UAV Trajectory Plan",
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    _set_world(ax, scenario)
    for i in range(trajectories.shape[0]):
        (line,) = ax.plot(trajectories[i, :, 0], trajectories[i, :, 1], linewidth=2.0, label=f"UAV {i + 1}")
        c = line.get_color()
        ax.scatter(*scenario.starts[i], marker="o", s=55, color=c)
        ax.scatter(*scenario.goals[i], marker="x", s=85, color=c)
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def animate_trajectories(
    scenario: Scenario,
    trajectories: np.ndarray,
    output_path: str | Path,
    min_separation: float,
    disturbance_step: Optional[int] = None,
    fps: int = 8,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    _set_world(ax, scenario)
    ax.set_title("Multi-Agent Formation Flight with Collision Avoidance")

    n_agents, T, _ = trajectories.shape
    lines = []
    markers = []
    safety_circles = []

    for i in range(n_agents):
        (line,) = ax.plot([], [], linewidth=2.0, label=f"UAV {i + 1}")
        c = line.get_color()
        (marker,) = ax.plot([], [], marker="o", markersize=8, linestyle="None", color=c)
        circle = Circle((0, 0), min_separation / 2.0, fill=False, alpha=0.25, edgecolor=c)
        ax.add_patch(circle)
        lines.append(line)
        markers.append(marker)
        safety_circles.append(circle)
        ax.scatter(*scenario.goals[i], marker="x", s=85, color=c)

    text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top")
    ax.legend(loc="lower right")

    def init():
        for line, marker, circle in zip(lines, markers, safety_circles):
            line.set_data([], [])
            marker.set_data([], [])
            circle.center = (0.0, 0.0)
        text.set_text("")
        return [*lines, *markers, *safety_circles, text]

    def update(k: int):
        for i in range(n_agents):
            lines[i].set_data(trajectories[i, : k + 1, 0], trajectories[i, : k + 1, 1])
            markers[i].set_data([trajectories[i, k, 0]], [trajectories[i, k, 1]])
            safety_circles[i].center = tuple(trajectories[i, k])

        positions = trajectories[:, k, :]
        min_d = np.inf
        for i in range(n_agents):
            for j in range(i + 1, n_agents):
                min_d = min(min_d, np.linalg.norm(positions[i] - positions[j]))
        suffix = ""
        if disturbance_step is not None and k == disturbance_step:
            suffix = "  |  disturbance + online replan"
        text.set_text(f"step {k + 1}/{T}  |  min pair distance: {min_d:.2f} m{suffix}")
        return [*lines, *markers, *safety_circles, text]

    anim = FuncAnimation(fig, update, init_func=init, frames=T, interval=1000 / fps, blit=False)
    anim.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
