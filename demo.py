from pathlib import Path

from metrics import compute_metrics
from planner import PlannerConfig, plan_trajectories, replan_after_disturbance
from scenarios import demo_scenario
from visualize import animate_trajectories, plot_trajectories


def main() -> None:
    out = Path("outputs")
    out.mkdir(exist_ok=True)

    scenario = demo_scenario()
    cfg = PlannerConfig(
        n_steps=24,
        min_separation=0.85,
        obstacle_clearance=0.35,
        max_step=1.20,
        maxiter=350,
    )

    print("Planning nominal multi-UAV trajectories...")
    nominal = plan_trajectories(scenario.starts, scenario.goals, scenario.obstacles, cfg)
    nominal_metrics = compute_metrics(
        nominal.trajectories,
        scenario.goals,
        scenario.obstacles,
        cfg.min_separation,
        cfg.obstacle_clearance,
    )

    print("Applying disturbance to UAV 2 and replanning online...")
    combined, replanned, disturbance_step = replan_after_disturbance(
        nominal.trajectories,
        scenario.goals,
        scenario.obstacles,
        disturbance_agent=1,
        disturbance=(0.0, 1.0),
        cfg=cfg,
    )
    disturbed_metrics = compute_metrics(
        combined,
        scenario.goals,
        scenario.obstacles,
        cfg.min_separation,
        cfg.obstacle_clearance,
    )

    print("\n=== Nominal plan ===")
    print(f"optimizer success : {nominal.optimizer_success}")
    print(f"safety feasible   : {nominal_metrics['feasible']}")
    print(f"solve time        : {nominal.solve_time_s:.3f} s")
    print(f"min separation    : {nominal_metrics['min_pair_distance']:.3f} m")
    print(f"obstacle clearance: {nominal_metrics['min_obstacle_clearance']:.3f} m")
    print(f"total path length : {nominal_metrics['path_length']:.3f} m")

    print("\n=== Disturbance + replan ===")
    print(f"replan feasible   : {replanned.success}")
    print(f"replan solve time : {replanned.solve_time_s:.3f} s")
    print(f"combined feasible : {disturbed_metrics['feasible']}")
    print(f"min separation    : {disturbed_metrics['min_pair_distance']:.3f} m")
    print(f"total path length : {disturbed_metrics['path_length']:.3f} m")

    plot_trajectories(scenario, nominal.trajectories, out / "nominal_plan.png", "Nominal Formation-Flight Plan")
    plot_trajectories(scenario, combined, out / "disturbance_replan.png", "Online Replanning after Disturbance")
    animate_trajectories(
        scenario,
        combined,
        out / "trajectory_replan.gif",
        min_separation=cfg.min_separation,
        disturbance_step=disturbance_step,
    )
    print("\nSaved outputs/nominal_plan.png")
    print("Saved outputs/disturbance_replan.png")
    print("Saved outputs/trajectory_replan.gif")


if __name__ == "__main__":
    main()
