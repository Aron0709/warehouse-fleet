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
| **Robust execution** | Delay and breakdown injection. Naive clock-driven execution vs. **Temporal Plan Graph / ADG** execution, BTPG-style online passing-order switching, and **local repair** around broken robots. Round 2: offline **BTPG-max**, **WinkTPG-style windowed** execution, and all of it inside a **lifelong order loop** with delays and random breakdowns. Shown in 3D MuJoCo renders and a live MuJoCo viewer (see below). |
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


## Robust execution: delays, breakdowns, TPG / BTPG

![naive vs stop-if-blocked vs BTPG + local repair, 3D MuJoCo](media/robust_mujoco.gif)

*Rendered in MuJoCo. The same 20-robot CBS plan is run three times under the same disturbance: per-step delays with p = 0.05, and robot 3 (red) breaks down for good at t = 6. **Left:** naive clock-driven execution drives other robots through the dead robot and through each other (red spheres mark collisions). **Middle:** the same plan with a "don't enter an occupied cell" rule never collides, but it deadlocks with 16 of 19 live robots delivered. **Right:** BTPG execution with local repair. Robots move only when their dependencies are done, and the robots stuck behind the dead one are replanned around it. Result: 0 collisions and 19/19 delivered. The counters are recomputed from the executed trajectories by the independent checker. Reproduce with `python scripts/make_mujoco_gif.py`.*

### The problem

A MAPF plan is a list of timed paths. It is collision-free only if every robot is exactly where the plan says at every tick. Real robots slip, wait for a person in the aisle, or stop with a fault. If you replay the plan by the clock (open loop), one late robot is enough to put two robots in the same cell. The usual quick fix is "don't drive into an occupied cell". That removes collisions, but robots then block each other head-on in 1-wide aisles and stop for good.

### What I built (`src/fleetsim/execution/`)

| Piece | What it does |
|---|---|
| **Disturbances** (`disturbances.py`) | Silent per-step delays: each robot independently fails to make its move with probability p. Reported breakdowns: robot r stops at tick s for d ticks, or forever. Everything is pre-sampled into masks, so **every policy faces exactly the same bad luck**. |
| **Naive (clock)** | Each robot replays its own timed path and advances one plan step per tick unless it is delayed. Nobody coordinates. |
| **Naive + stop-if-blocked** | The same, but a robot never enters an occupied cell (following a robot that leaves in the same tick is allowed, swaps are not). |
| **TPG / ADG** (`tpg.py`, Hönig et al. 2016/2019) | Paths are compressed to the sequence of cells each robot visits, so waits disappear. Type-1 edges keep each robot's moves in order. A type-2 edge says: if robot i visits cell v before robot j does in the plan, j may enter v only after i has left it. A robot moves when all incoming edges are satisfied. Same-tick following and the plan's own synchronous rotations are allowed (greatest-fixpoint move set). Swaps are rejected explicitly as a second line of defence. |
| **BTPG-style switching** | Type-2 edges are stored **pairwise** (every pair of visits to a cell, not only consecutive visits), so every passing order can be flipped on its own. If robot j is ready, the robot i it waits for has not reached the cell yet, and j will leave the cell again (it is not j's parking spot), the pair is reversed first-come-first-served. The reversal is kept only if a DFS finds no new cycle in the graph, because a cycle would be a deadlock. A switch is applied only when every ordering that blocks j can be reversed. |
| **Local repair** | After a robot has reported a fault for 5 ticks, it is treated as an obstacle. The current TPG is rolled forward in a dry run, with no delays and the broken robot frozen. Robots that finish in the dry run keep that trajectory unchanged. Only the robots that would get stuck are replanned, with space-time A* against everyone else's fixed trajectories, on a map where the broken robot's cell is a wall (up to 5 prioritized restarts). A new TPG is then built from the merged plan. If that fails: global CBS w=1.2 (1 CPU-s), then prioritized planning. If everything fails: retry 5 ticks later, because the jam may have moved by then. When a frozen robot recovers, it is replanned the same way. |

The safety argument for TPG/BTPG has two parts. All visits to a cell are totally ordered, because every pair has an edge. A robot enters a cell only after every earlier visitor has left, and no later visitor can enter before it leaves. This holds for any delays. Liveness comes from acyclicity: each switch is cycle-checked, and the initial graph comes from a collision-free plan. `test_property_tpg_execution_never_collides` (Hypothesis, 150 random cases per run: 2 to 14 robots, p ∈ [0, 0.6], none/transient/permanent breakdowns, all four TPG variants) checks the executed trajectories with the independent checker. It also asserts that no run deadlocks unless a robot breaks down permanently.

### Evaluation

`scripts/run_robust.py` sweeps 10, 20 and 30 robots. For each size it uses 20 random start/goal instances on the 31 × 15 warehouse. Each instance is planned once with CBS w=1.2 (2 CPU-s), with prioritized planning as the fallback: 45 instances were solved by CBS and 15 by prioritized planning. The sweep crosses delay p ∈ {0, 0.05, 0.1, 0.2, 0.3} with three scenarios (no breakdown, one robot down for 30 ticks, one robot down for good) and 2 disturbance seeds. That gives **1,800 disturbance samples, each executed by all 6 policies (10,800 executions)**. Raw rows are in `results/robust.jsonl` and tables in `results/robust_tables.md`, generated by `scripts/make_robust_report.py`. A run counts as "deadlocked" if it stopped (40 ticks without movement, with no temporary breakdown pending) while a live robot could still have reached its goal. In 36 permanent-breakdown samples, the dead robot walled in some other robot's goal, for example by dying on that goal cell. Those robots are excluded for every policy alike.

**Safety and liveness** (pooled over robot counts and p):

| Breakdown | Method | Runs with a collision | Collisions / run | Runs deadlocked | Live robots delivered |
|---|---|---|---|---|---|
| none | Naive (clock) | 73.0% | 16.11 | 0.0% | 100.0% |
| none | Naive + stop-if-blocked | 0.0% | 0.00 | 61.8% | 75.2% |
| none | TPG / BTPG (± repair) | 0.0% | 0.00 | 0.0% | 100.0% |
| 30-tick | Naive (clock) | 87.5% | 18.14 | 0.0% | 100.0% |
| 30-tick | Naive + stop-if-blocked | 0.0% | 0.00 | 75.0% | 73.1% |
| 30-tick | TPG / BTPG (± repair) | 0.0% | 0.00 | 0.0% | 100.0% |
| permanent | Naive (clock) | 85.5% | 17.46 | 0.0% | 100.0% |
| permanent | Naive + stop-if-blocked | 0.0% | 0.00 | 77.7% | 72.2% |
| permanent | TPG | 0.0% | 0.00 | 71.3% | 86.1% |
| permanent | BTPG | 0.0% | 0.00 | 67.5% | 87.3% |
| permanent | TPG + repair | 0.0% | 0.00 | **0.0%** | **100.0%** |
| permanent | BTPG + repair | 0.0% | 0.00 | **0.0%** | **100.0%** |

Across all 7,200 TPG-family executions the independent checker found **0 vertex and 0 swap collisions**. ("Delivered 100 %" for naive means robots drove *through* each other to get there.)

**Cost of safety vs delay probability and fleet size** (no breakdown; makespan / planned makespan; full table in `results/robust_tables.md`):

| Robots | p | Naive collisions / run | Stop-if-blocked deadlocked | Naive makespan | TPG makespan | BTPG makespan | BTPG switches / run |
|---|---|---|---|---|---|---|---|
| 10 | 0.05 | 2.23 | 30.0% | 1.049 | 1.060 | 1.061 | 0.25 |
| 10 | 0.3 | 4.05 | 55.0% | 1.429 | 1.454 | 1.453 | 0.38 |
| 20 | 0.05 | 9.70 | 80.0% | 1.047 | 1.055 | 1.055 | 1.60 |
| 20 | 0.3 | 21.27 | 100.0% | 1.469 | 1.545 | 1.540 | 1.88 |
| 30 | 0.05 | 27.02 | 100.0% | 1.056 | 1.084 | 1.082 | 3.98 |
| 30 | 0.3 | 58.17 | 100.0% | 1.462 | 1.613 | 1.604 | 5.55 |

![collisions, deadlocks and makespan vs delay probability](media/robust_delay.png)

**Breakdowns** (sum of costs = sum of completion times / planned; only samples in which that method finished):

| Robots | Breakdown | TPG delivered | BTPG delivered | TPG+repair delivered | BTPG+repair delivered | TPG SoC ratio | BTPG + repair SoC ratio | Repairs needing global replan |
|---|---|---|---|---|---|---|---|---|
| 10 | 30-tick | 100% | 100% | 100% | 100% | 1.464 | 1.401 | 0 / 400 |
| 20 | 30-tick | 100% | 100% | 100% | 100% | 1.432 | 1.326 | 13 / 400 |
| 30 | 30-tick | 100% | 100% | 100% | 100% | 1.512 | 1.372 | 65 / 411 |
| 10 | permanent | 93.0% | 93.9% | 100% | 100% | – | – | 0 / 200 |
| 20 | permanent | 88.4% | 89.3% | 100% | 100% | – | – | 6 / 208 |
| 30 | permanent | 82.5% | 83.9% | 100% | 100% | – | – | 31 / 208 |

![deadlock rate under breakdowns](media/robust_breakdown.png)

**Reading the results honestly:**
- **Open-loop execution is not safe even at small delays.** With 30 robots and a 5 % per-step delay, the naive executor averaged 27 collision events per run. The obvious "don't drive into an occupied cell" patch removes the collisions but deadlocked in **100 %** of those runs.
- **TPG makes execution collision-free and deadlock-free under any delay. The price is a few percent of makespan.** Naive replay finishes sooner only because it ignores conflicts: at 20 robots and p = 0.1 its makespan ratio is 1.133 vs 1.153 for TPG, at 30 robots and p = 0.3 it is 1.462 vs 1.613. That gap is the waiting that naive execution skips by colliding.
- **The BTPG-style switching barely helps on this benchmark.** Its biggest gain is 0.6 % of makespan (30 robots, p = 0.3: 1.613 → 1.604), with 0.05 to 5.6 switches per run. Most blocked situations in this map are aisle passes, which cannot be switched: reversing them closes a cycle, or the waiting robot's next cell is its parking spot. Under a permanent breakdown without repair, BTPG lets slightly more robots slip past before the dead robot locks the graph (deadlocked runs 71.3 % → 67.5 %). At 30 robots and p = 0 it even made the makespan 0.4 % worse than TPG (1.004 vs 1.000), because first-come-first-served is a greedy rule.
- **A permanent breakdown is what really breaks TPG.** Every robot ordered after the dead robot at its cell waits forever: 71 % of runs deadlocked. **Local repair fixes all of them** (0 deadlocks, 100 % of reachable goals delivered). On average it replans only 2.2 robots per repair attempt, and only 228 of 3,640 repairs needed a global replan. Under a 30-tick breakdown, repair also cuts the delay imposed on everyone else: sum-of-costs ratio 1.512 → 1.372 at 30 robots. The broken robot itself still loses 30 ticks, so the makespan ratio barely moves (1.851 for TPG vs 1.835 to 1.846 with repair).
- **Cost:** TPG/BTPG execution takes 2 to 9 CPU-ms per run. The repair variants take 13 ms per run at 10 robots and about 300 ms per run at 30 robots. That is dominated by the occasional global CBS fallback with its 1 s budget.

### What failed and how I fixed it (robust execution)

1. **My first BTPG never switched anything.** Across my first 18 test runs it made 0 switches. I logged every blocked robot in a 20-robot run with p = 0.1. There were 22 situations where a robot was held back by exactly one robot that had not yet arrived. In 15 of those cases the cell was the waiting robot's *goal*, so it would park there and the other robot could never pass. In the remaining 7, reversing the edge closed a cycle (a head-on pass in an aisle). Both refusals are correct. I relaxed the rule from "exactly one blocker" to "every blocker can be reversed, otherwise undo all". Switches went from 0 to up to 5.6 per run, but the makespan gain stayed below 1 %. I report that as measured rather than tuning the benchmark until BTPG wins. Offline BTPG-max followed in round 2 (below).
2. **Two cells of the first sweep had identical numbers.** The 10-robot rows for p = 0.1 and p = 0.2 both showed 2.88 naive collisions per run and 35 % deadlocks. My seed formula `10·seed + 100·p` mapped (seed 1, p = 0.1) and (seed 0, p = 0.2) to the same RNG stream and the same breakdown. I changed it to a collision-free seed layout and reran the whole sweep. All numbers above come from the rerun.
3. **"Local repair still deadlocks 5 % of permanent-breakdown runs."** That was the first sweep's result, and it had two causes. In 46 of 57 cases the robot had died *on another robot's goal cell*. No policy can deliver that robot, so the analysis now detects walled-in goals (by BFS with the dead robots as walls) and excludes them for every method alike. The other 11 were 30-robot jams where the local prioritized replan, the global CBS and the prioritized fallback all failed at the moment of the fault. I added prioritized restarts (the failed robot is promoted) and a retry every 5 ticks, because the jam keeps moving. All 7 reproduced cases then succeeded, and the rerun has 0 deadlocks (44 repair attempts failed, and a later retry succeeded every time).
4. **The broken robot was off-camera in the first 3D render.** It had died in the rightmost column, which the camera clipped. Per-frame GIF palettes also turned the robot colours grey-brown by the end. The camera now frames the whole floor, the GIF uses one shared palette, and the case search requires that the naive run actually drives into the dead robot and that the breakdown is away from the map edge.

Limitations (round 1): one-shot instances, not the lifelong RHCR loop (round 2 adds it). Delays are i.i.d. per step. Following in the same tick is allowed, as in the planners and the checker. A stricter "cell must already be empty" model would make TPG slower. Round 2 adds a grid-based WinkTPG-style windowed policy, not the continuous-time / kinodynamic original.

## Round 2: offline BTPG-max, windowed (WinkTPG-style) execution, and a lifelong loop

![TPG vs BTPG-max vs WinkTPG-style in the lifelong loop, 3D MuJoCo](media/lifelong_mujoco.gif)

*Rendered in MuJoCo from one cell of the lifelong sweep: 25 robots, the same Poisson orders, the same per-step delays (p = 0.05) and the same 48 random breakdowns for all three panels. The clip starts 30 s before the longest jam of the synchronous TPG run (181 ticks without any robot moving). Over the whole simulated hour: TPG with synchronous windows delivered 415 orders/h with 3 deadlock episodes, BTPG-max with synchronous windows 517/h with 3, and WinkTPG-style asynchronous windows with BTPG-max 1,213/h with 0. Colours show the task state (grey idle, blue to pick, orange picking, green to drop, purple dropping), red = broken down. The jams form where to-drop robots (green) queue for the dead-end stations on the left. The independent checker found 0 collisions in all three runs (`results/lifelong_gif.log`). Reproduce with `python scripts/make_lifelong_gif.py`.*

Round 1 left three things open: online BTPG switching gained at most 0.6 %, there was no offline BTPG-max and no windowed (WinkTPG-style) execution, and everything ran on one-shot instances. Round 2 adds all three and runs them inside a lifelong order loop. References: BTPG (Su, Veerapaneni and Li, AAAI 2024) and its offline maximal variant BTPG-max (AAAI 2026), WinkTPG (window-based TPG replanning), and local handling of broken-down agents (arXiv 2508.03777), which round 1's local repair follows.

### What I built

| Piece | What it does |
|---|---|
| **Offline BTPG-max** (`execution/btpg_max.py`) | Before execution, a greedy pass marks a *maximal* set of passing orders as bidirectional. The safety condition is that **every** orientation of the chosen set is acyclic. Then whatever first-come-first-served choices are made at run time, the graph cannot deadlock, and safety holds for any orientation because every pair of visits to a cell stays ordered one way or the other. A candidate is accepted if none of its reversed edges can close a cycle in a graph that holds the fixed edges plus *both* directions of everything already chosen. That test is conservative, so when it finds a path, an exact search (each group used in one direction only, node budget, budget exhaustion = reject) gets the final say. The unit of reversal is a **group**: two robots that share a run of aisle cells (following each other, or passing the same stretch in opposite directions one after the other) can only swap their order for the whole run, because reversing one cell of the run always closes a cycle through the next one. At run time an unresolved group is oriented toward the robot that is ready to enter the run now (not delayed, fixed dependencies met) if the other one is not. |
| **WinkTPG-style windowed execution** (`execution/windowed.py`) | Only the next W = 10 steps are committed as a TPG. A new window is planned from the robots' *actual* positions (windowed CBS w = 1.2, prioritized fallback) when a robot has finished its window short of its goal, when some robot is 2 or more steps behind the window's schedule, or when a robot breaks down or recovers. Broken robots become walls for the others. Switching TPGs is always safe because every replan starts from the current, collision-free positions. Windowed planning can livelock, so if the summed distance to goal has not improved for 3 windows, one full-horizon plan is committed. This is grid-based, not the continuous-time / kinodynamic original. |
| **Lifelong loop** (`lifelong_exec.py`) | Poisson orders (1,500/h offered, above what the fleet can serve, so throughput measures capacity), greedy nearest-robot allocation, 3 s pick and drop, silent per-step delays with probability p, and random reported breakdowns (Poisson, 2 per robot-hour, 20 to 60 s each). Every policy plans with the same windowed prioritized planner (W = 12) and executes the cut window as a TPG. **Synchronous** policies (`tpg`, `btpg`, `btpg_max`) plan the next window once every working robot has finished the current one, the usual "execute the window through the ADG, then replan" loop. **Asynchronous** policies replan as soon as one robot finished its window or got a new goal (`async_tpg`), plus the lag trigger (`wink`), plus BTPG-max inside each window (`wink_bmax`). Robots stuck behind a broken robot trigger a replan after 5 ticks without movement. The independent checker runs on the whole executed trajectory. |
| **Live viewer** (`scripts/view.py`) | Simulates a lifelong run and plays it in MuJoCo's interactive viewer (`mujoco.viewer.launch_passive`). Colours show the task state, broken robots are red. |

### Results

All numbers below come from `results/btpg_max.jsonl` (one-shot, 3,600 executions), `results/lifelong_exec.jsonl` (lifelong, 72 runs of one simulated hour each), `results/round2_diagnostics.log` and `results/lifelong_gif.log`. The tables are generated by `scripts/make_round2_report.py` into `results/round2_tables.md`, which has every (robots, p, scenario) cell.

**Safety.** The independent checker found **0 collisions in all 3,600 one-shot executions and in all 72 lifelong runs** (0 invalid moves). Hypothesis property tests cover BTPG-max, BTPG-max + repair and the windowed policy (`tests/test_round2.py`), and a test flips random subsets of the BTPG-max groups and checks that every orientation is acyclic.

#### One-shot: does BTPG-max beat TPG when the fleet gets denser?

Same instance generator, delay model and disturbance seeds as round 1, 10 instances per size (CBS w = 1.2 plan, prioritized fallback, plans cached in `results/btpg_max_plans.json`), p ∈ {0, 0.1, 0.3}, 2 disturbance seeds. Sum of costs (SoC) and makespan are divided by the plan's own values and averaged over samples in which every method finished.

No breakdown, delay p = 0.3:

| Robots | samples | TPG SoC | BTPG (online) SoC | **BTPG-max** SoC | BTPG-max vs TPG | Windowed (Wink-style) SoC | Windowed vs TPG | BTPG-max groups / reversed per run |
|---|---|---|---|---|---|---|---|---|
| 10 | 20 | 1.464 | 1.462 | **1.462** | -0.1% | 1.509 | +3.1% | 3.4 / 0.05 |
| 20 | 20 | 1.517 | 1.512 | **1.505** | -0.8% | 1.791 | +18.0% | 10.2 / 1.15 |
| 30 | 20 | 1.601 | 1.594 | **1.591** | -0.6% | 1.868 | +16.6% | 22.7 / 2.70 |
| 35 | 19 | 1.663 | 1.658 | **1.651** | -0.7% | 2.394 | +44.0% | 28.5 / 5.89 |

One robot down for 30 ticks, p = 0.1:

| Robots | samples | TPG SoC | BTPG (online) SoC | **BTPG-max** SoC | BTPG-max vs TPG | Windowed (Wink-style) SoC | Windowed vs TPG | BTPG-max groups / reversed per run |
|---|---|---|---|---|---|---|---|---|
| 10 | 20 | 1.365 | 1.354 | **1.354** | -0.8% | 1.408 | +3.1% | 3.4 / 0.10 |
| 20 | 20 | 1.344 | 1.340 | **1.349** | +0.4% | 1.392 | +3.6% | 10.2 / 0.65 |
| 30 | 20 | 1.430 | 1.403 | **1.409** | -1.5% | 1.679 | +17.4% | 22.7 / 2.10 |
| 35 | 20 | 1.513 | 1.476 | **1.491** | -1.5% | 1.615 | +6.8% | 28.3 / 4.50 |

One robot down for good (repair variants; the plain graphs deadlock by construction, see round 1):

| Robots | method | runs | deadlocked | delivered | SoC ratio | collisions |
|---|---|---|---|---|---|---|
| 10 | TPG + repair | 60 | 0 (0.0%) | 100.0% | 1.034 | 0 |
| 10 | BTPG-max + repair | 60 | 0 (0.0%) | 100.0% | 1.033 | 0 |
| 10 | Windowed (Wink-style) | 60 | 0 (0.0%) | 100.0% | 1.054 | 0 |
| 20 | TPG + repair | 60 | 0 (0.0%) | 100.0% | 1.163 | 0 |
| 20 | BTPG-max + repair | 60 | 0 (0.0%) | 100.0% | 1.163 | 0 |
| 20 | Windowed (Wink-style) | 60 | 2 (3.3%) | 99.8% | 1.356 | 0 |
| 30 | TPG + repair | 60 | 0 (0.0%) | 100.0% | 1.274 | 0 |
| 30 | BTPG-max + repair | 60 | 0 (0.0%) | 100.0% | 1.270 | 0 |
| 30 | Windowed (Wink-style) | 60 | 1 (1.7%) | 99.9% | 1.503 | 0 |
| 35 | TPG + repair | 60 | 0 (0.0%) | 100.0% | 1.277 | 0 |
| 35 | BTPG-max + repair | 60 | 0 (0.0%) | 100.0% | 1.282 | 0 |
| 35 | Windowed (Wink-style) | 60 | 8 (13.3%) | 98.1% | 1.645 | 0 |

#### Lifelong: orders per hour under delays and breakdowns

Mean of 2 seeds, 3600 s each, 1500 orders/h offered, breakdowns 2 per robot-hour (20 to 60 s), window 12, lag trigger 2 steps. A deadlock episode is 60 or more ticks in which no robot moves although a working robot is away from a reachable goal.

| Robots | p | TPG | BTPG (online) | BTPG-max | async windows | **WinkTPG-style** | WinkTPG-style + BTPG-max | deadlock episodes sync / async |
|---|---|---|---|---|---|---|---|---|
| 10 | 0.05 | 498 | 492 | 500 | 638 | **638** | 638 | 0 / 0 |
| 10 | 0.2 | 385 | 391 | 384 | 534 | **533** | 532 | 0 / 0 |
| 20 | 0.05 | 832 | 828 | 613 | 1046 | **1052** | 1054 | 4 / 0 |
| 20 | 0.2 | 632 | 636 | 638 | 864 | **845** | 848 | 0 / 0 |
| 25 | 0.05 | 263 | 467 | 328 | 1190 | **1200** | 1200 | 21 / 0 |
| 25 | 0.2 | 414 | 193 | 684 | 952 | **950** | 956 | 4 / 0 |

![round 2: one-shot SoC vs density, lifelong throughput vs density](media/round2_density.png)

**Reading the results honestly:**
- **BTPG-max is safe but barely faster than TPG, also when the fleet gets denser.** It finds more bidirectional groups as density grows (3.4 / 10.2 / 22.7 / 28.3 per instance at 10 / 20 / 30 / 35 robots), but only a few are actually executed in the reversed order (at most 5.9 per run), and the SoC change against TPG stays between -3.0 % and +0.4 % in every cell of the sweep. Online round-1 BTPG is as good or better in some dense cells (35 robots, 30-tick breakdown, p = 0.1: 1.476 vs 1.491 for BTPG-max; at p = 0.3: 1.876 vs 1.878). Why so small: (1) in 1-wide aisles robots mostly follow each other, and that order cannot be changed: of 700.3 eligible pairs in a 30-robot plan only 16.2 can be reversed one by one, and only 22.7 of 120.5 eligible runs (`results/round2_diagnostics.log`); (2) a bidirectional group only helps if, at run time, the robot planned to go first is late exactly when the other one is ready, which with i.i.d. delays is rare; (3) most TPG delay is follow-the-leader waiting inside an aisle, which no reordering removes.
- **Windowed replanning hurts on one-shot instances.** Even with no delays at all (p = 0) its SoC is +9.8 % / +29.6 % above TPG at 20 / 30 robots: replacing a full-horizon CBS plan by 10-step windows makes myopic choices in the aisles, and the delays it reacts to do not win that back (+3 % to +44 % at p = 0.3, worst at 35 robots). The only cells where it beats TPG are 10 robots with a 30-tick breakdown (−1.9 % at p = 0, −1.2 % at p = 0.3). Without a permanent breakdown it also stalled twice, both on the same 35-robot instance at p = 0.3, while every TPG-family run finished. Under a permanent breakdown it deadlocked in 11 of 240 runs, where TPG + local repair never did (open issue, see below).
- **In the lifelong loop the win is asynchrony, not the lag trigger or BTPG-max.** Replanning as soon as one robot needs a new window, instead of waiting for the whole fleet to finish the current one, gives **+26 % to +39 % orders/hour at 10 and 20 robots** (e.g. 20 robots, p = 0.05: 832 → 1,052/h) and keeps the 25-robot fleet out of gridlock (async: 0 deadlock episodes in 36 runs; synchronous: 29 episodes, all at 20 to 25 robots). The lag trigger on top of that changes throughput by −2.3 % to +0.8 % (`async windows` vs `WinkTPG-style` columns), and BTPG-max inside the asynchronous windows by +0.6 % at most.
- **The synchronous rows at 20 to 25 robots are dominated by gridlock luck,** not by the execution policy. Whether a run hits a gridlock at a dead-end station decides the mean: BTPG-max is 26 % *below* TPG at 20 robots and p = 0.05 because one of its two seeds gridlocked 4 times (390 vs 834 orders/h; the other seed: 836 vs 831) and 65 % above it at 25 robots and p = 0.2. With 2 seeds these differences are noise and I do not read them as BTPG effects.
- **Cost:** BTPG-max's offline pass takes milliseconds (it runs once per window in the lifelong loop: plan time 2.6 vs 2.3 ms at 10 robots). The asynchronous policies replan 1,100 to 2,300 times per simulated hour at 1.5 to 12 ms of CPU per replan.

### Live 3D viewer (`scripts/view.py`)

```bash
pip install -e ".[sim3d]"
mjpython scripts/view.py --robots 25 --policy wink     # macOS: launch_passive needs mjpython
python scripts/view.py --robots 25 --policy tpg         # Linux / Windows
python scripts/view.py --no-viewer --duration 120       # headless smoke test
```

The script first simulates a lifelong run (default 900 s, 25 robots, p = 0.1, 4 breakdowns per robot-hour; a few seconds of CPU) and prints throughput, collisions and deadlock episodes. It then plays the run in MuJoCo's interactive viewer (`mujoco.viewer.launch_passive`) at `--speed` simulated seconds per real second. Drag to orbit, right-drag to pan, scroll to zoom. Robot colours show the task state (grey idle, blue to pick, orange picking, green to drop, purple dropping) and broken robots turn red. `--policy` takes any of `tpg`, `btpg`, `btpg_max`, `async_tpg`, `wink`, `wink_bmax`, so a jam under `tpg` and the same orders under `wink` can be watched side by side in two windows.

### What failed and how I fixed it (round 2)

1. **BTPG-max over single pairs found almost nothing to make bidirectional.** In my first version every passing-order pair was its own candidate. On the 30-robot plans it accepted on average 16.2 of 700.3 eligible pairs. The cause is the map: in a 1-wide aisle robots *follow* each other, and reversing the order at one cell of a shared stretch always closes a cycle through the next cell (the robot behind would have to overtake). I changed the unit of reversal to the whole shared run of cells (a *group*), which is a legal reordering: the second robot passes the whole stretch before the first one enters it. That gives 22.7 accepted groups of 120.5 eligible, covering 58.7 pairs per 30-robot plan. That is still a small fraction, because inside a crowded aisle the order is fixed by geometry, not by the plan. `scripts/round2_diagnostics.py` reproduces both counts for every density.
2. **A synchronous lifelong run froze for 376 ticks.** 20 robots, p = 0.05, `btpg`: the windowed prioritized planner failed from the same jammed state 376 times in a row (376 of 603 replans). It is incomplete, and with a fixed seed it fails the same way every time, so the finished window was never replaced. Fix: vary the planner's seed on every call and, if it still fails, fall back to a plan that always exists, in which robots that cannot be planned wait in place for the window and the others are planned around them. Same run after the fix: 0 deadlock episodes, longest freeze 4 ticks, 0 planner failures, 833 instead of 745 orders/h.
3. **The first lifelong sweep at 30 robots did not finish in useful time.** With several robots queued for the same dead-end station, planning failed on most ticks, and my CBS fallback then spent its full time budget on every tick. I replaced the CBS fallback in the lifelong loop by the static fallback from item 2 and capped the lifelong density sweep at 25 robots. The one-shot sweep goes up to 35.
4. **The windowed policy deadlocked in a case Hypothesis found** (8 robots, one dies at t = 1, nobody moved for 40 ticks). I added a no-progress rule: if the summed distance to goal has not improved for 3 windows, commit one full-horizon plan. Honest caveat: after I also made the window planner's seed vary per call, the case finishes at t = 40 with or without the rule (`results/round2_diagnostics.log`), so I cannot show that the rule is what fixed it. It stays in as a safety net.
5. **Open issue: the windowed policy still deadlocks in 11 of 240 permanent-breakdown runs** (none with TPG + local repair). In the 20-robot case I traced (instance 5), a robot whose goal was the dead robot's cell held its position, as the rule says, but that position was another robot's goal, so the other robot could never finish. The fix is to send robots with unreachable goals to a parking cell that is nobody's goal. I found this after the sweep and did not rerun it, so the table shows the failing version.
6. **The synchronous lifelong policies gridlock at dead-end stations from 20 robots on** (29 deadlock episodes in 36 synchronous runs, 0 in 36 asynchronous ones). I have not isolated why synchronous replanning is so much more prone to it. My working hypothesis is that all robots stop at their window ends at the same time, packed into the station approaches, and the prioritized window planner cannot untangle such a packed state. Station approach lanes (round-0 next steps) would remove the dead ends.

## What failed and how I fixed it (planning)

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

python scripts/run_robust.py                # delay/breakdown sweep -> results/robust.jsonl
python scripts/make_robust_report.py        # results/robust_tables.md + media/robust_*.png
pip install -e ".[sim3d]"                   # MuJoCo (optional; MUJOCO_GL=egl on headless Linux)
python scripts/make_mujoco_gif.py           # media/robust_mujoco.gif

# round 2
python scripts/run_btpg_max.py --instances 10 --probs 0 0.1 0.3 > results/btpg_max.log
python scripts/run_lifelong_exec.py --sizes 10 20 25 > results/lifelong_exec.log
python scripts/make_round2_report.py        # results/round2_tables.md + media/round2_density.png
python scripts/round2_diagnostics.py > results/round2_diagnostics.log
python scripts/make_lifelong_gif.py         # media/lifelong_mujoco.gif
mjpython scripts/view.py --robots 25 --policy wink   # live 3D viewer (macOS: mjpython)
```

Layout: `src/fleetsim/{warehouse,orders,allocation,sim,viz,viz3d,cli}.py`, `src/fleetsim/mapf/{astar,prioritized,cbs,mdd,checker,common}.py`, `src/fleetsim/execution/{disturbances,tpg,executors,btpg_max,windowed}.py`, `src/fleetsim/lifelong_exec.py`, tests in `tests/`, experiment drivers in `scripts/`, raw results in `results/`.

## Next steps

- **Corridor/target symmetry reasoning** (Li et al. 2020) and **disjoint splitting**. These attack exactly the head-on aisle conflicts that blow up CBS here.
- **Full ECBS / EECBS**: a focal search in the low level as well, not only the high level.
- **PBS** (priority-based search) as a third lifelong planner. RHCR reports it as the strongest choice for dense warehouses.
- **Station queueing**: approach lanes at the pack stations instead of dead-end bays, which are the main congestion point.
- **Allocation that sees congestion**: an auction or a Hungarian cost that adds expected waiting at the station to travel distance.
- Robust execution: continuous-time, kinodynamic WinkTPG (the windowed policy here is grid-based), a full-horizon fallback in the lifelong loop for the gridlocks at dead-end stations (see round 2), and station approach lanes, which would remove most of those gridlocks.

## License

MIT
