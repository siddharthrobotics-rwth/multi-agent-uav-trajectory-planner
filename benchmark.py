from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np

from metrics import compute_metrics
from planner import PlannerConfig, plan_trajectories, straight_line_trajectories
from scenarios import random_scenario


def run_benchmark(num_scenarios: int, seed: int, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Fewer waypoints than the showcase demo keeps a 100-scenario benchmark practical.
    cfg = PlannerConfig(n_steps=16, maxiter=170, min_separation=0.80, obstacle_clearance=0.30, max_step=1.55)

    rows = []
    for k in range(num_scenarios):
        scenario = random_scenario(rng, n_agents=4, n_obstacles=2)

        baseline = straight_line_trajectories(scenario.starts, scenario.goals, cfg.n_steps)
        base_m = compute_metrics(
            baseline, scenario.goals, scenario.obstacles, cfg.min_separation, cfg.obstacle_clearance
        )

        result = plan_trajectories(scenario.starts, scenario.goals, scenario.obstacles, cfg)
        opt_m = compute_metrics(
            result.trajectories,
            scenario.goals,
            scenario.obstacles,
            cfg.min_separation,
            cfg.obstacle_clearance,
        )

        rows.append({
            "scenario": k,
            "baseline_feasible": int(base_m["feasible"]),
            "baseline_min_pair_distance": base_m["min_pair_distance"],
            "baseline_min_obstacle_clearance": base_m["min_obstacle_clearance"],
            "baseline_path_length": base_m["path_length"],
            "optimized_feasible": int(opt_m["feasible"]),
            "optimized_min_pair_distance": opt_m["min_pair_distance"],
            "optimized_min_obstacle_clearance": opt_m["min_obstacle_clearance"],
            "optimized_path_length": opt_m["path_length"],
            "optimized_solve_time_s": result.solve_time_s,
            "optimizer_success": int(result.optimizer_success),
        })
        print(f"[{k + 1:03d}/{num_scenarios}] feasible={bool(opt_m['feasible'])} solve={result.solve_time_s:.2f}s")

    csv_path = output_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    base_success = 100.0 * mean(r["baseline_feasible"] for r in rows)
    opt_success = 100.0 * mean(r["optimized_feasible"] for r in rows)
    avg_time = mean(r["optimized_solve_time_s"] for r in rows)
    avg_base_len = mean(r["baseline_path_length"] for r in rows)
    avg_opt_len = mean(r["optimized_path_length"] for r in rows)

    summary = (
        f"Scenarios: {num_scenarios}\n"
        f"Seed: {seed}\n"
        f"Straight-line feasibility: {base_success:.1f}%\n"
        f"Optimized feasibility: {opt_success:.1f}%\n"
        f"Mean optimizer solve time: {avg_time:.3f} s\n"
        f"Mean straight-line path length: {avg_base_len:.3f} m\n"
        f"Mean optimized path length: {avg_opt_len:.3f} m\n"
    )
    (output_dir / "benchmark_summary.txt").write_text(summary)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["Straight line", "Joint optimizer"], [base_success, opt_success])
    ax.set_ylabel("Feasible scenarios [%]")
    ax.set_ylim(0, 100)
    ax.set_title("Collision/Obstacle-Free Success Rate")
    for i, v in enumerate([base_success, opt_success]):
        ax.text(i, min(v + 2, 98), f"{v:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(output_dir / "benchmark_success.png", dpi=160)
    plt.close(fig)

    print("\n" + summary)
    print(f"Saved {csv_path}")
    print(f"Saved {output_dir / 'benchmark_success.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the multi-agent UAV planner.")
    parser.add_argument("--num", type=int, default=100, help="number of randomized scenarios")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run_benchmark(args.num, args.seed, args.output_dir)


if __name__ == "__main__":
    main()
