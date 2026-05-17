# UAV Smoke Screen Deployment Optimization

**全国大学生数学建模竞赛 — 省级一等奖**  
Optimal deployment strategy of smoke screen projectiles launched by UAVs against incoming missiles.

## Problem Overview

An incoming missile (300 m/s) flies toward a decoy target, while a real cylindrical target (radius 7 m, height 10 m) is positioned nearby. UAVs (70–140 m/s) deploy smoke screen projectiles that form spherical clouds (radius 10 m, sinking at 3 m/s, lasting 20 s). The goal is to maximize the effective obscuration time — the duration during which all 5 key points of the real target are simultaneously covered from the missile's line of sight.

## Key Innovation: Space Reduction Search

As the number of decision variables grows (4 → 8 → 12 across 5 sub-problems), the solution space explodes exponentially. The **Space Reduction Search** algorithm addresses this by:

1. **Geometric constraint mapping** — Projecting the 3D missile-UAV encounter geometry onto a 2D plane
2. **Linear programming (LP) bounding** — Defining the feasible region's boundaries via 4 LP constraints
3. **Bounded domain transformation** — Converting the planar feasible region back to 3D space with tolerance margins

This transforms an infinite, unbounded search space into a compact, bounded feasible region, enabling efficient hybrid optimization.

## 5-Level Progressive Problem Structure

| Level | Problem | Decision Variables | Method |
|-------|---------|-------------------|--------|
| Q1 | Single bomb baseline verification | — | 4-body dynamics + 5-point occlusion detection |
| Q2 | Single bomb optimization | 4 (θ, v, t_release, t_fuse) | GA + Nelder-Mead |
| Q3 | Single UAV, 3 bombs (**core**) | 8 (per bomb × 2 + global) | **Space Reduction** + GA + SA + LBD proxy |
| Q4 | 3 UAVs × 1 bomb each | 12 | Space Reduction + GA + SA |
| Q5 | Multi-UAV × multi-missile assignment | Hierarchical | Heuristic allocation + GA + SA |

## Algorithm Architecture

```
┌──────────────────────────────────────────────────┐
│           Two-Stage Evaluation Pipeline           │
│                                                   │
│   Coarse stage (dt = 0.06s) → LBD proxy gate     │
│   Fine stage   (dt = 0.03s) → full evaluation    │
└──────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────┐
│         Memetic Hybrid Optimization               │
│                                                   │
│   GA:     pop=180, gens=34, cx=0.9, mut=0.20     │
│   SA:     elite 12%, 22 steps, α=0.90, σ=0.03   │
│   LBD:    xy_feasible + XZ_proj + height + prox  │
└──────────────────────────────────────────────────┘
```

## Repository Structure

```
├── python/
│   ├── scene_setup.py                 # Scenario constants & 3D visualization
│   ├── q2_single_ga_nm.py             # Q2: GA + Nelder-Mead optimization
│   ├── q2_numba_accelerated.py        # Q2: Numba JIT accelerated version
│   ├── q3_space_reduction_ga_sa.py    # Q3: Space Reduction + GA+SA (core)
│   ├── q3_visualization.py            # Q3: 3D animation & visualization
│   ├── q3_single_uav.py               # Q3: Single UAV optimal solution
│   ├── q3_sensitivity.py              # Q3: Sensitivity analysis
│   ├── q4_multi_uav_ga_sa.py          # Q4: Multi-UAV coordination
│   ├── q4_sensitivity.py              # Q4: Sensitivity analysis
│   └── q5_missile_animation.py        # Q5: Multi-missile visualization
├── matlab/
│   ├── FY1.m, FY2.m                   # Feasible region scanning
│   ├── A5question.m, A5visual.m       # 5-problem visualization
│   ├── drawTargetCylinder.m           # Target cylinder drawing utility
│   ├── plot_one_fig.m                 # Single figure plotter
│   └── pointSegDistXZ.m / XZ2.m       # Point-to-segment distance tools
├── figures/                           # Result visualizations
└── README.md
```

## Requirements

```
numpy>=1.21
scipy>=1.7
matplotlib>=3.4
numba>=0.55      # only needed for q2_numba_accelerated.py
pandas>=1.3      # only needed for q4_sensitivity.py
```

## Usage

```bash
# Q2: Single bomb optimization (GA + Nelder-Mead)
python python/q2_single_ga_nm.py

# Q3: Core Space Reduction + GA+SA
python python/q3_space_reduction_ga_sa.py

# Q3: Visualization
python python/q3_visualization.py

# Q4: Multi-UAV coordination
python python/q4_multi_uav_ga_sa.py
```

## Results

Key results from the competition paper (省级一等奖):

- Single bomb obscuration time improved from 1.41 s (baseline) to 4.60 s (optimized) — **3.26× improvement**
- GA+SA hybrid converges within ~10 generations
- Space Reduction constrains the search from unbounded space to a compact LP-bounded region

## Competition Context

- **Competition**:全国大学生数学建模竞赛 (China National Mathematical Contest in Modeling)
- **Award**: Provincial First Prize (省级一等奖)
- **Role**: Team leader, modeling lead, Space Reduction Search algorithm designer
- **Code**: Python (core optimization) + MATLAB (feasibility scanning & visualization)

## License

MIT
