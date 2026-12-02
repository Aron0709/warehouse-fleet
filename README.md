# fleetsim: a multi-robot warehouse fleet simulator

**5 to 20 robots share a grid warehouse. They take orders from a Poisson stream, manage their batteries, and plan collision-free paths jointly with Conflict-Based Search. An independent checker verifies that no two robots ever collide.**

![20 robots running CBS](media/fleet.gif)

*20 robots, bounded-suboptimal CBS (w = 1.2) with Hungarian task allocation at 900 orders/hour. Colours show task state. Thin lines are each robot's planned path for the current window, stars mark goals, grey squares are orders no robot has taken yet, and the bar under each robot is its battery. The collision counter in the overlay is recomputed from the frames themselves.*

---

## What this is

This is a small, readable reimplementation of the core loop of an AMR fleet manager (the Kiva/Amazon Robotics, Locus or Symbotic kind):

| Layer | What's implemented |
|---|---|
| **World** | Procedural aisle warehouse (31 × 15 grid): 2-deep shelf blocks, 1-wide aisles, 5 dead-end pick/pack stations, 20 charging bays. All-pairs shortest-path table (scipy). |
| **Demand** | Seeded Poisson order stream. Each order is a pick at a random shelf face plus a drop at a random station. |
| **Task allocation** | FIFO greedy-nearest baseline vs. **Hungarian** batch assignment (`scipy.optimize.linear_sum_assignment`). Both are *energy-aware*: a robot only takes an order if its battery covers pick, then drop, then home, with 1.5× slack and a 10 % reserve. |
| **Battery** | Each move costs 0.1 %. Below 30 % a robot returns to its own charger and charges at 0.5 %/s until it reaches 80 %. |
| **Path planning (MAPF)** | **Space-time A\*** low level, with vertex and edge (swap) constraints, a service-dwell "hold" and a conflict-avoidance table. **Prioritized planning** (reservation table) is the baseline. **CBS** is the main method, with bypass, MDD-based cardinal conflict prioritisation (ICBS), and an optional bounded-suboptimal focal search (w ≥ 1). |
| **Lifelong execution** | Rolling-Horizon Collision Resolution (RHCR): every robot is replanned jointly, but conflicts are resolved only for the next W = 10 s. Replanning happens whenever a robot gets a new goal, and at least every 5 s. The fallback chain is CBS → prioritized → everyone waits, and the last step is trivially collision-free. |
| **Verification** | `check_paths` works from raw (x, y) coordinates and shares no code with the planners. It checks vertex collisions, swap collisions, teleports and obstacle hits on the **executed** trajectory of every run. |

## Architecture

```mermaid
flowchart LR
    subgraph Demand
        O[Poisson order stream<br/>seeded] --> Q[(FIFO order queue)]
    end
    subgraph FM["Fleet manager (every 1 s tick)"]
        Q --> A{"Allocator<br/>greedy / Hungarian<br/>+ battery feasibility"}
        A -->|goal: shelf face| SM[Robot state machines<br/>idle → to_pick → picking →<br/>to_drop → dropping → idle<br/>low battery → to_charge → charging]
        SM -->|goals, service holds| P[MAPF planner<br/>rolling horizon W=10]
        P -->|CBS / CBS-w| LL[Space-time A*<br/>vertex + edge constraints]
        P -.->|timeout| PP[Prioritized fallback] -.->|fail| WAIT[All wait]
        P --> EX[Execute 1 step]
        EX --> SM
    end
    EX --> H[(Executed trajectory)]
    H --> C[Independent collision checker]
    H --> M[Metrics: throughput, latency,<br/>utilization, planner CPU]
```

## How it works

**Space-time A\*** (`mapf/astar.py`) searches over `(cell, t)` states with five actions: four moves and wait. The heuristic is the true graph distance from the precomputed table, so it is exact when no other robots are present. Constraints come in three kinds: vertex `(cell, t)`, edge `(u, v, t)` and "permanent from t" (a robot parked at its goal). A path may stop at the goal only once no later constraint touches the goal cell. In rolling-horizon mode, any node at `t = W` is terminal with cost `W + dist(cell, goal)`, which keeps the search small.

**Prioritized planning** (`mapf/prioritized.py`) works through the robots in a fixed order. Robots held in place by a service dwell go first, then the robot with the longest remaining trip. Each path is written into a reservation table: the occupied cells, the reverse edges that would create a swap, and the parking cell after arrival. If a robot fails, it is promoted to the front and the plan restarts, with a random shuffle after a few failed tries. The method is fast but incomplete (see the swap test below).

**CBS** (`mapf/cbs.py`) runs a best-first search over a constraint tree. At each node it finds a conflict, splits it into two children (one constraint per robot), and replans only that robot with space-time A\*. On top of textbook CBS it has three additions:
- **Bypass**: if a child has the same cost and fewer conflicts, its path is adopted into the parent and no split happens.
- **Cardinal-first conflict choice**: an MDD for each robot (`mapf/mdd.py`) shows whether a conflict sits at a width-1 level. If it does, every optimal path goes through it, so splitting it raises the lower bound.
- **Focal search** (`suboptimality=w`): among open nodes whose cost is within `w ×` the lower bound, expand the one with the fewest conflicts. The returned cost is provably ≤ w × optimal. With `w = 1` this is plain optimal CBS.

**Simulator** (`sim.py`): each 1 s tick does four things in order: order arrivals, allocation, (re)planning, and one step of execution plus the state machines. Picking and dropping each take 3 s of standing still. That requirement goes to the planner as a "hold", so CBS cannot schedule a robot away mid-pick.

## Results

Every number below comes from `results/lifelong.jsonl` and `results/oneshot.json`, produced by the scripts in `scripts/`. The tables are generated by `make_plots.py`. Machine: Apple M3 laptop shared with other heavy jobs. Planner budgets are in CPU time.

### Lifelong fleet simulation

Setup: 30 simulated minutes (1,800 × 1 s ticks), 900 orders/hour of Poisson demand, 3 s pick and 3 s drop, RHCR window W = 10, 0.5 CPU-s planner budget per replan, and **2 seeds per cell (36 runs)**. "Fallback replans" is the share of replans where the main planner ran out of budget and prioritized planning was used instead. No replan ever fell through to the all-wait fallback.

**Headline:** the independent checker found **0 collisions, 0 swaps and 0 invalid moves across all 36 runs** (756,000 robot-steps = 210 robot-hours, 10,784 orders delivered, 25,458 joint replans).

runs: 36, total charging trips: 487, lowest battery seen: 20.2%, total collisions: 0, invalid moves: 0

| Robots | Planner | Allocator | Throughput (orders/h) | Mean latency (s) | p90 latency (s) | Backlog at end | Utilization | Plan CPU mean / p95 (ms) | Fallback replans | Collisions |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | Prioritized A* | greedy | 311 | 560 | 970 | 293 | 0.85 | 0.3 / 1 | 0.0% | 0 |
| 5 | Prioritized A* | hungarian | 315 | 551 | 969 | 291 | 0.85 | 0.3 / 1 | 0.0% | 0 |
| 5 | CBS w=1.2 | greedy | 320 | 547 | 954 | 288 | 0.85 | 3.5 / 5 | 0.3% | 0 |
| 5 | CBS w=1.2 | hungarian | 327 | 541 | 946 | 285 | 0.85 | 2.4 / 5 | 0.0% | 0 |
| 5 | CBS (optimal) | greedy | 321 | 549 | 957 | 288 | 0.85 | 5.7 / 10 | 0.4% | 0 |
| 5 | CBS (optimal) | hungarian | 327 | 538 | 941 | 285 | 0.85 | 5.5 / 11 | 0.6% | 0 |
| 10 | Prioritized A* | greedy | 568 | 311 | 558 | 164 | 0.84 | 0.8 / 1 | 0.0% | 0 |
| 10 | Prioritized A* | hungarian | 572 | 303 | 552 | 162 | 0.84 | 0.9 / 1 | 0.0% | 0 |
| 10 | CBS w=1.2 | greedy | 607 | 270 | 484 | 145 | 0.84 | 18.9 / 33 | 2.2% | 0 |
| 10 | CBS w=1.2 | hungarian | 612 | 268 | 480 | 142 | 0.84 | 21.7 / 51 | 2.6% | 0 |
| 10 | CBS (optimal) | greedy | 609 | 272 | 483 | 144 | 0.84 | 49.6 / 425 | 6.0% | 0 |
| 10 | CBS (optimal) | hungarian | 618 | 259 | 461 | 140 | 0.84 | 51.2 / 501 | 5.7% | 0 |
| 20 | Prioritized A* | greedy | 879 | 49 | 73 | 9 | 0.60 | 2.2 / 3 | 0.0% | 0 |
| 20 | Prioritized A* | hungarian | 878 | 48 | 72 | 10 | 0.59 | 2.2 / 3 | 0.0% | 0 |
| 20 | CBS w=1.2 | greedy | 878 | 42 | 62 | 10 | 0.52 | 42.8 / 293 | 4.1% | 0 |
| 20 | CBS w=1.2 | hungarian | 880 | 42 | 62 | 8 | 0.52 | 36.2 / 133 | 3.4% | 0 |
| 20 | CBS (optimal) | greedy | 880 | 44 | 66 | 8 | 0.54 | 189.5 / 505 | 30.8% | 0 |
| 20 | CBS (optimal) | hungarian | 882 | 43 | 65 | 8 | 0.53 | 177.0 / 505 | 28.4% | 0 |

![lifelong metrics](media/lifelong_metrics.png)

**Reading the table honestly:**
- **5 and 10 robots cannot keep up with 900 orders/hour.** The backlog grows (285 to 293 orders left at 5 robots, 140 to 164 at 10), so latency in those rows is dominated by queueing. **20 robots meet demand**: 872 to 884 completed per hour against 900 arriving, with a backlog of 8 to 10.
- **CBS pays off when traffic is the bottleneck.** At 10 robots, CBS w=1.2 completes **607 to 612 orders/h vs 568 to 572** for prioritized planning (about +7 %). At 20 robots, where both meet demand, CBS cuts mean order latency from **48 to 49 s to 42 s** (about −13 %, p90 72 to 73 s → 62 s). The cost is planner CPU: about 2 ms per replan for prioritized vs 36 to 43 ms for CBS w=1.2 at 20 robots.
- **Optimal CBS is not practical at 20 robots in this map.** It exceeded its 0.5 s budget on 28 to 31 % of replans (prioritized took over) and gave no better results than w = 1.2, which fell back on only 3 to 4 %.
- **Hungarian vs greedy allocation is a small effect here**: at most +2 % throughput (5 robots, 320 → 327/h) and at most 13 s less mean latency (10 robots with optimal CBS, where queueing dominates). With a FIFO queue and one robot freeing up at a time, the batch assignment rarely sees more than one free robot. Hungarian would matter more with batched releases or a congestion-aware cost.
- Utilization at 20 robots is lower for CBS (0.52 to 0.54) than for prioritized (0.59 to 0.60) at the same throughput. CBS robots finish orders faster, so each robot spends less time "on a task".

### One-shot MAPF (planner quality in isolation)

These are 25 random start/goal instances per size on the same map, planned to the goal (no window), with a 2 CPU-s budget. SoC / LB is the sum of costs divided by the sum of each robot's shortest-path distance, averaged only over instances that **all three** planners solved.

| Agents | Planner | Solved | Mean SoC / lower bound (on instances all solved) | Median CPU (ms) | Collisions |
|---|---|---|---|---|---|
| 5 | Prioritized A* | 25/25 | 1.0668 (25 inst.) | 0.8 | 0 |
| 10 | Prioritized A* | 25/25 | 1.1490 (23 inst.) | 3.4 | 0 |
| 15 | Prioritized A* | 25/25 | 1.1414 (16 inst.) | 7.8 | 0 |
| 20 | Prioritized A* | 25/25 | 1.1885 (3 inst.) | 10.6 | 0 |
| 5 | CBS w=1.2 | 25/25 | 1.0195 (25 inst.) | 1.1 | 0 |
| 10 | CBS w=1.2 | 25/25 | 1.0460 (23 inst.) | 13.5 | 0 |
| 15 | CBS w=1.2 | 25/25 | 1.0438 (16 inst.) | 68.2 | 0 |
| 20 | CBS w=1.2 | 22/25 | 1.0531 (3 inst.) | 237.5 | 0 |
| 5 | CBS (optimal) | 25/25 | 1.0180 (25 inst.) | 1.3 | 0 |
| 10 | CBS (optimal) | 23/25 | 1.0298 (23 inst.) | 49.7 | 0 |
| 15 | CBS (optimal) | 16/25 | 1.0235 (16 inst.) | 426.2 | 0 |
| 20 | CBS (optimal) | 3/25 | 1.0233 (3 inst.) | 2001.4 | 0 |

![one-shot MAPF](media/oneshot_mapf.png)

Prioritized planning always returned *a* solution here (it can fail; see the swap test), but its paths were 7 to 19 % longer than the lower bound. Optimal CBS stayed within 2 to 3 % and CBS w=1.2 within 2 to 5 %. Optimal CBS solves only 3/25 of the 20-agent instances in 2 s, while w = 1.2 solves 22/25 with near-optimal cost.


## What failed and how I fixed it

These are real problems I hit while building this, with numbers from the runs where they showed up.

1. **Textbook CBS ran out of time on 20 robots.** On 20 random start/goal pairs with a 10-step window and a 2 s budget, plain CBS solved **0 of 5** instances and expanded about 7,000 constraint-tree nodes each time. I logged which conflicts were being split. A single pair of robots accounted for 2,640 of the 6,981 splits: they met head-on in a 1-wide shelf aisle. This is the classic *corridor symmetry*: CBS tries every "who waits where, for how long" combination one constraint at a time. Fixes, measured on 10 instances with a 1 s budget:
   - **bypass**: 3/10 solved
   - plus **MDD-based cardinal-conflict prioritisation**: 5/10
   - plus **focal search with w = 1.05**: 8/10
   - with **w = 1.2**: 10/10

   For this reason the lifelong benchmark reports optimal CBS and CBS w=1.2 side by side, and counts how often each had to fall back to prioritized planning. Corridor reasoning is the proper fix and is listed under next steps.
2. **Prioritized planning is incomplete, and I have a test that proves it.** Two robots swap ends of a corridor that has a single side pocket. Whichever robot plans first drives straight through, and the second has no time left to reach the pocket. `test_swap_conflict_detected_and_resolved` asserts that prioritized planning fails there, while CBS finds the optimum (sum of costs 11: one robot ducks into the pocket, the other waits once). My own hand-computed "optimal" for that test was 12. CBS was right and I was wrong.
3. **Robots ran their batteries almost flat.** In an early 10-robot run the minimum battery reached **0.5 %**. The allocator handed a long order to any robot above the 25 % threshold, and only afterwards did the robot head home. I fixed it with **energy-aware allocation**: an order is feasible only if the battery covers robot → shelf → station → home with 1.5× slack and keeps a 10 % reserve. I also moved the return threshold to 30 %. The lowest battery level in the final sweep is reported below.
4. **Planner timing depended on what else the machine was doing.** The benchmark shared an 8-core laptop with other heavy jobs (load average 30 to 360 during the runs). With wall-clock budgets, a busy machine produced more CBS timeouts and therefore different results. Budgets and the reported planner times now use **process CPU time** (`time.process_time`). Some noise remains: cache and SMT contention still change how much search fits into 0.5 CPU-seconds. Two otherwise identical CBS-20 runs fell back on 25 % (234/941) and 28 % (270/970) of replans.
5. **The first full sweep was killed halfway through** and saved nothing. The sweep now appends each finished run to `results/lifelong.jsonl` and skips finished runs when restarted.
6. A small Python trap: `fleetsim/mapf/__init__.py` re-exports the function `cbs`, which shadows the submodule `fleetsim.mapf.cbs`. Monkey-patching it for conflict logging therefore needs `sys.modules["fleetsim.mapf.cbs"]`.

## How to run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                   # tests, a few seconds
fleetsim --robots 10 --planner bcbs --allocator hungarian --duration 1800

python scripts/run_benchmark.py --workers 3  # lifelong sweep -> results/lifelong.json
python scripts/run_oneshot.py               # one-shot MAPF  -> results/oneshot.json
python scripts/make_plots.py                # media/*.png + results/tables.md
python scripts/make_gif.py                  # media/fleet.gif + media/fleet_frame.png
```

Layout: `src/fleetsim/{warehouse,orders,allocation,sim,viz,cli}.py`, `src/fleetsim/mapf/{astar,prioritized,cbs,mdd,checker,common}.py`, tests in `tests/`, experiment drivers in `scripts/`, raw results in `results/`.

## Next steps

- **Corridor/target symmetry reasoning** (Li et al. 2020) and **disjoint splitting**. These attack exactly the head-on aisle conflicts that blow up CBS here.
- **Full ECBS / EECBS**: a focal search in the low level as well, not only the high level.
- **PBS** (priority-based search) as a third lifelong planner. RHCR reports it as the strongest choice for dense warehouses.
- **Station queueing**: approach lanes at the pack stations instead of dead-end bays, which are the main congestion point.
- **Allocation that sees congestion**: an auction or a Hungarian cost that adds expected waiting at the station to travel distance.
- Continuous-time execution with robot kinematics and delay robustness (k-robust CBS / action dependency graphs).

## License

MIT
