# Multi-Agent UAV Trajectory Planner

An optimization-based 2-D multi-UAV trajectory planning demo for **formation flight**, **static-obstacle avoidance**, **inter-agent collision avoidance**, and **online replanning after a disturbance**.

This is intentionally a compact, understandable project rather than a giant simulator stack: the planning logic is the point.

## What it demonstrates

- Joint trajectory optimization for 4+ UAVs
- Pairwise minimum-separation constraints implemented as smooth safety penalties
- Static circular-obstacle avoidance
- Formation tracking while moving toward assigned goals
- Smooth trajectories / control-effort regularization
- Mid-flight disturbance injection and online replanning
- Randomized scenario benchmarking
- GIF + plot outputs suitable for a portfolio or application

## Method

Each UAV trajectory is represented by a sequence of 2-D waypoints. Start and goal states are fixed, and the internal waypoints are optimized jointly.

The objective is

\[
J = w_p J_{path} + w_s J_{smooth} + w_f J_{formation}
    + w_o J_{obstacle} + w_c J_{collision} + w_v J_{step}.
\]

The key safety requirements are:

\[
\|p_i(t)-p_j(t)\| \ge d_{min}
\]

for every pair of UAVs, and

\[
\|p_i(t)-c_k\| \ge r_k + d_{clear}
\]

for every circular obstacle. In this one-day MVP these constraints are enforced through strong differentiable penalty/barrier terms so the whole problem can be solved with SciPy's L-BFGS-B optimizer. The implementation supplies an analytic gradient for the complete objective, making optimization and large randomized benchmarks fast enough for interactive use.

The formation term tracks desired offsets relative to the fleet centroid. Desired offsets are interpolated from the initial configuration to the final formation, so scattered agents can converge into formation without an instantaneous jump.

## Project structure

```text
multi_agent_uav_planner/
├── planner.py          # objective, optimizer, feasibility checks, replanning
├── scenarios.py        # deterministic demo + random scenario generator
├── metrics.py          # safety, path length, smoothness, formation metrics
├── visualize.py        # PNG and GIF visualization
├── demo.py             # flagship demonstration
├── benchmark.py        # randomized baseline-vs-optimizer evaluation
├── requirements.txt
├── outputs/
└── README.md
```

## Quick start

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\\Scripts\\Activate.ps1

pip install -r requirements.txt
python demo.py
```

Expected generated files:

```text
outputs/nominal_plan.png
outputs/disturbance_replan.png
outputs/trajectory_replan.gif
```

## Benchmark

Quick smoke test:

```bash
python benchmark.py --num 10
```

Portfolio run:

```bash
python benchmark.py --num 100 --seed 7
```

The benchmark compares a naive straight-line baseline with the joint optimizer and stores:

- scenario-level results in `outputs/benchmark_results.csv`
- aggregate numbers in `outputs/benchmark_summary.txt`
- a success-rate plot in `outputs/benchmark_success.png`


## Included reference benchmark

The repository already contains the output of a deterministic 100-scenario run (`--num 100 --seed 7`) using four agents and two random obstacles per scenario. On the included scenario generator:

- Straight-line baseline feasible: **5/100 scenarios**
- Joint optimizer feasible: **100/100 scenarios**
- Mean optimized solve time on the build environment: **~0.058 s/scenario**
- Mean path length: **45.19 m baseline vs 45.62 m optimized**

The solve-time number is hardware-dependent, and these figures are a regression/reference run on the included synthetic generator—not a claim of real-world flight performance.

## Disturbance / online replanning

`demo.py` first plans a nominal fleet trajectory. Halfway through the flight, UAV 2 is displaced from its planned position (a simple proxy for a wind gust or tracking error). The planner then warm-starts a new optimization over the remaining horizon while preserving the same goals, obstacle map and safety requirements.

## Why no ROS 2 in the MVP?

The core contribution here is trajectory planning and optimization. ROS 2/Gazebo can be added later as an execution/visualization layer without changing the planner itself. Keeping the first version dependency-light makes the mathematical method easy to inspect and reproduce.

## Future scope / roadmap

The current implementation is deliberately lightweight: a 2-D point-mass waypoint planner that demonstrates the core multi-agent optimization problem cleanly. A natural next step is to grow it toward a more realistic autonomous-flight stack.

### 1. Higher-fidelity vehicle dynamics

- Replace waypoint-only motion with a **double-integrator model** containing position and velocity states.
- Add acceleration, velocity, turn-rate, and curvature limits.
- Extend the model toward **fixed-wing kinematics/dynamics**, including heading, minimum airspeed, bank-angle constraints, and bounded climb/descent rates.
- Move from purely geometric feasibility toward dynamically executable trajectories.

### 2. Hard safety constraints

The MVP uses differentiable soft penalties because they are simple and fast to prototype. A stronger formulation would include:

- Explicit nonlinear inequality constraints for inter-agent separation.
- Explicit obstacle-clearance constraints.
- Sequential Quadratic Programming (SQP), Sequential Convex Programming (SCP), or interior-point methods.
- Constraint-violation diagnostics and guaranteed feasibility checks.
- Safety margins that adapt to relative velocity rather than using a single fixed distance.

### 3. Receding-horizon Model Predictive Control

Instead of planning once and replanning after one injected disturbance, the planner could run continuously in a receding-horizon loop:

1. Observe the current fleet state.
2. Optimize trajectories over a finite future horizon.
3. Execute only the first control segment.
4. Receive new state/environment information.
5. Re-optimize.

This would turn the project from an offline trajectory optimizer into an **online multi-agent MPC framework**.

### 4. Robust planning under uncertainty

Real aircraft operate with uncertain state estimates and uncertain disturbances. Future work could introduce:

- Stochastic wind disturbances.
- Sensor/state-estimation noise.
- Uncertain obstacle locations.
- Robust or chance-constrained optimization.
- Monte-Carlo safety analysis.
- Tube MPC / uncertainty envelopes around nominal trajectories.

A key research question would be how much safety margin is required to maintain a target probability of conflict-free flight under uncertainty.

### 5. Moving obstacles and dynamic airspace

The current obstacles are static circles. The environment could be extended with:

- Moving aircraft/vehicles with predicted trajectories.
- Time-dependent no-fly zones.
- Dynamic weather cells.
- Temporary airspace restrictions.
- Crossing traffic and head-on conflict scenarios.

This would require reasoning in **space and time**, not only geometric 2-D space.

### 6. Decentralized / distributed planning

The present optimizer plans all UAV trajectories jointly in a centralized problem. For larger fleets, future versions could investigate:

- Distributed Model Predictive Control.
- Consensus-based optimization.
- ADMM-based distributed trajectory optimization.
- Priority-based decentralized planning.
- Limited communication range and packet loss.
- Local-neighborhood interaction instead of all-to-all coordination.

This would make scalability and communication constraints first-class parts of the problem.

### 7. Formation reconfiguration

The current system transitions toward a prescribed final formation. A more capable planner could:

- Switch between line, V, diamond, column, and echelon formations.
- Reconfigure formation based on obstacle geometry.
- Assign agents to formation slots automatically.
- Handle temporary formation break-up and recovery.
- Optimize both **formation shape and trajectory** simultaneously.

### 8. Heterogeneous fleets

The current agents are identical point masses. A richer scenario could contain vehicles with different:

- Maximum speeds.
- Turning capabilities.
- Safety radii.
- Energy budgets.
- Sensor ranges.
- Mission roles.

The planner would then need to coordinate a **heterogeneous multi-agent fleet** rather than interchangeable UAVs.

### 9. Energy-aware trajectory planning

Instead of minimizing only geometric/control costs, the objective could include:

- Estimated propulsion energy.
- Battery state-of-charge.
- Wind-relative energy expenditure.
- Arrival-time constraints.
- Multi-objective trade-offs between safety, time, smoothness, and energy.

This would enable Pareto-style analysis of competing mission objectives.

### 10. Learning-assisted optimization

Machine learning can be used to **assist** optimization rather than replace it. Possible extensions include:

- Train a neural network to predict high-quality initial trajectories.
- Learn optimizer warm starts from previously solved scenarios.
- Predict active constraints before optimization.
- Learn cost-function weights from expert demonstrations.
- Use a Graph Neural Network to encode interactions between a variable number of agents.

A useful experiment would compare cold-start optimization against learned warm starts on solve time, feasibility, and final cost.

### 11. Reinforcement-learning comparison

A later research branch could compare optimization-based planning against multi-agent reinforcement learning methods. Relevant questions include:

- Can a learned policy react faster than online optimization?
- How well does it generalize to unseen fleet sizes and obstacle layouts?
- What safety guarantees are lost compared with constrained optimization?
- Can RL provide a proposal trajectory that is subsequently made safe by an optimizer?

A hybrid **learning + optimization safety layer** would be particularly interesting.

### 12. Better optimization algorithms and baselines

The project can be extended beyond L-BFGS-B with comparisons against:

- SLSQP.
- IPOPT / CasADi.
- Sequential Convex Programming.
- CHOMP-style trajectory optimization.
- Sampling-based planners such as RRT*.
- A* / prioritized multi-agent planning baselines.

Benchmarks should compare success rate, minimum separation, trajectory cost, solve time, and scaling with fleet size.

### 13. Scalability studies

The current demonstration focuses on a small fleet. Future experiments should increase:

- Number of UAVs.
- Number of obstacles.
- Planning horizon length.
- Environment density.

The main study would measure how compute time grows with fleet size and identify where centralized joint optimization becomes impractical.

### 14. ROS 2 integration

The optimizer is currently standalone Python by design. A robotics integration layer could include:

- A ROS 2 planner node.
- Per-UAV state subscribers.
- Trajectory publishers.
- Parameters for safety distance and formation geometry.
- Runtime replanning services/actions.
- RViz markers for planned trajectories and safety regions.

Keeping the planner independent of ROS makes this integration straightforward without coupling the optimization core to middleware.

### 15. Gazebo / simulation environment

A higher-fidelity visualization and testing environment could use Gazebo to:

- Simulate multiple UAVs simultaneously.
- Add realistic motion and disturbances.
- Visualize formation transitions in 3-D.
- Validate whether optimized waypoint trajectories remain feasible when tracked by controllers.

### 16. PX4 / ArduPilot integration

For a hardware-oriented extension, optimized trajectories could be converted into setpoints for PX4 or ArduPilot through a ROS 2 / MAVLink interface. This would require:

- Trajectory tracking controllers.
- Coordinate-frame conversion.
- Timing and interpolation of setpoints.
- Failsafe handling.
- Simulation-in-the-loop testing before hardware deployment.

### 17. Full 3-D planning

The current planner is 2-D. Extending the state to `(x, y, z)` would introduce:

- Altitude separation.
- Climb/descent constraints.
- 3-D obstacles.
- Layered traffic flows.
- Formation geometry in three dimensions.

This is an important step toward realistic aviation trajectory planning.

### 18. Mission-level planning

A longer-term version could combine low-level trajectory optimization with higher-level task allocation:

- Assign destinations/tasks to UAVs.
- Determine visiting order for multiple targets.
- Reassign tasks after a vehicle failure.
- Jointly optimize task assignment and collision-free trajectories.

This would connect **multi-agent task planning** with **continuous trajectory optimization**.

### 19. Failure and contingency handling

Robust fleet operation should also consider abnormal events:

- One UAV stops responding.
- One UAV loses speed or maneuverability.
- Communication between agents is lost.
- A new obstacle/no-fly zone appears suddenly.

The remaining agents should replan while maintaining safe separation and, where possible, reform the formation.

### 20. Research-grade evaluation

A mature version should include a reproducible evaluation suite with:

- Hundreds or thousands of seeded scenarios.
- Multiple difficulty levels.
- Ablation studies for every objective term.
- Statistical confidence intervals.
- Hardware-independent timing methodology.
- Unit and regression tests for safety metrics.
- Automatic plots/tables generated from benchmark CSVs.

Potential research questions include:

- How does formation tightness affect feasibility in cluttered environments?
- How much does warm starting reduce solve time?
- When does centralized optimization stop scaling acceptably?
- Can learned initializations improve speed without reducing safety?
- How do soft penalties compare with explicit hard constraints?
- How robust is the planner to wind/state-estimation error?

The long-term goal would be to evolve this repository from a compact portfolio demonstration into a **robust, scalable, real-time multi-aircraft trajectory-planning testbed**.

## CV-ready description

**Multi-Agent UAV Trajectory Planning — Python, SciPy, NumPy**  
Developed a joint optimization-based trajectory planner for multi-UAV formation flight with obstacle avoidance and inter-agent separation; implemented disturbance-triggered online replanning and benchmarked safety, path length and computation time across randomized scenarios.

## Notes

This is a portfolio/research prototype, not a flight-certified guidance system. The current vehicle model is intentionally simplified to 2-D waypoint motion.
