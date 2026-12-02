## Lifelong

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

## One-shot MAPF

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
