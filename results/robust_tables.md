Disturbance samples: 1800 (each executed by all 6 policies = 10800 executions). Robots [10, 20, 30], delay p [0.0, 0.05, 0.1, 0.2, 0.3].

Plans: cbs_w1.2: 45 instances, prioritized: 15 instances

### Safety and liveness (all robot counts and delay probabilities pooled)

Deadlocked = execution stopped while a live robot could still have reached its goal. Delivered = share of those robots that did. Robots whose goal was walled in by the dead robot (it died on or in front of their goal) are excluded from both, for every method alike.

| Breakdown | Method | Runs | Runs with a collision | Collisions / run | Runs deadlocked | Live robots delivered |
|---|---|---|---|---|---|---|
| none | Naive (clock) | 600 | 73.0% | 16.11 | 0.0% | 100.0% |
| none | Naive + stop-if-blocked | 600 | 0.0% | 0.00 | 61.8% | 75.2% |
| none | TPG | 600 | 0.0% | 0.00 | 0.0% | 100.0% |
| none | BTPG | 600 | 0.0% | 0.00 | 0.0% | 100.0% |
| none | TPG + repair | 600 | 0.0% | 0.00 | 0.0% | 100.0% |
| none | BTPG + repair | 600 | 0.0% | 0.00 | 0.0% | 100.0% |
| transient | Naive (clock) | 600 | 87.5% | 18.14 | 0.0% | 100.0% |
| transient | Naive + stop-if-blocked | 600 | 0.0% | 0.00 | 75.0% | 73.1% |
| transient | TPG | 600 | 0.0% | 0.00 | 0.0% | 100.0% |
| transient | BTPG | 600 | 0.0% | 0.00 | 0.0% | 100.0% |
| transient | TPG + repair | 600 | 0.0% | 0.00 | 0.0% | 100.0% |
| transient | BTPG + repair | 600 | 0.0% | 0.00 | 0.0% | 100.0% |
| permanent | Naive (clock) | 600 | 85.5% | 17.46 | 0.0% | 100.0% |
| permanent | Naive + stop-if-blocked | 600 | 0.0% | 0.00 | 77.7% | 72.2% |
| permanent | TPG | 600 | 0.0% | 0.00 | 71.3% | 86.1% |
| permanent | BTPG | 600 | 0.0% | 0.00 | 67.5% | 87.3% |
| permanent | TPG + repair | 600 | 0.0% | 0.00 | 0.0% | 100.0% |
| permanent | BTPG + repair | 600 | 0.0% | 0.00 | 0.0% | 100.0% |

### Delays only (no breakdown): cost of safety

Makespan ratio = executed makespan / planned makespan, averaged over samples where TPG and BTPG both finished (with no breakdown they always do). Naive makespans are shown for reference only; those runs collide.

| Robots | p | Naive collisions / run | Stop-if-blocked deadlocked | Naive makespan ratio | TPG makespan ratio | BTPG makespan ratio | BTPG switches / run |
|---|---|---|---|---|---|---|---|
| 10 | 0.0 | 0.00 | 0.0% | 1.000 | 1.000 | 1.000 | 0.05 |
| 10 | 0.05 | 2.23 | 30.0% | 1.049 | 1.060 | 1.061 | 0.25 |
| 10 | 0.1 | 1.95 | 35.0% | 1.115 | 1.123 | 1.123 | 0.25 |
| 10 | 0.2 | 3.75 | 52.5% | 1.268 | 1.300 | 1.302 | 0.45 |
| 10 | 0.3 | 4.05 | 55.0% | 1.429 | 1.454 | 1.453 | 0.38 |
| 20 | 0.0 | 0.00 | 0.0% | 1.000 | 0.994 | 0.994 | 1.20 |
| 20 | 0.05 | 9.70 | 80.0% | 1.047 | 1.055 | 1.055 | 1.60 |
| 20 | 0.1 | 12.32 | 80.0% | 1.133 | 1.153 | 1.152 | 1.75 |
| 20 | 0.2 | 16.62 | 95.0% | 1.271 | 1.317 | 1.315 | 2.12 |
| 20 | 0.3 | 21.27 | 100.0% | 1.469 | 1.545 | 1.540 | 1.88 |
| 30 | 0.0 | 0.00 | 0.0% | 1.000 | 1.000 | 1.004 | 2.85 |
| 30 | 0.05 | 27.02 | 100.0% | 1.056 | 1.084 | 1.082 | 3.98 |
| 30 | 0.1 | 36.02 | 100.0% | 1.121 | 1.167 | 1.160 | 4.70 |
| 30 | 0.2 | 48.55 | 100.0% | 1.296 | 1.385 | 1.384 | 5.15 |
| 30 | 0.3 | 58.17 | 100.0% | 1.462 | 1.613 | 1.604 | 5.55 |

### Breakdowns: one robot stops for 30 ticks (transient) or for good (permanent)

Delivered = share of live robots (the permanently broken one excluded) that reached their goal (walled-in goals excluded). Makespan and sum-of-costs ratios (executed / planned) are averaged over the samples in which that method finished, so for a permanent breakdown TPG/BTPG are averaged only over the easy samples where the dead robot was in nobody's way. SoC sums the completion times of delivered robots, and the planned SoC includes the broken robot, so permanent-breakdown SoC ratios are biased low.

| Robots | Breakdown | TPG delivered | BTPG delivered | TPG+repair delivered | BTPG+repair delivered | TPG makespan / SoC ratio | BTPG | TPG+repair | BTPG+repair | Global-replan fallbacks / repairs |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | transient | 100.0% | 100.0% | 100.0% | 100.0% | 1.830 / 1.464 | 1.824 / 1.451 | 1.804 / 1.400 | 1.805 / 1.401 | 0/400 |
| 10 | permanent | 93.0% | 93.9% | 100.0% | 100.0% | 1.118 / 1.000 | 1.121 / 1.001 | 1.192 / 1.042 | 1.196 / 1.043 | 0/200 |
| 20 | transient | 100.0% | 100.0% | 100.0% | 100.0% | 1.815 / 1.432 | 1.801 / 1.416 | 1.798 / 1.327 | 1.802 / 1.326 | 13/400 |
| 20 | permanent | 88.4% | 89.3% | 100.0% | 100.0% | 1.148 / 1.067 | 1.157 / 1.078 | 1.294 / 1.151 | 1.300 / 1.152 | 6/200 |
| 30 | transient | 100.0% | 100.0% | 100.0% | 100.0% | 1.851 / 1.512 | 1.829 / 1.491 | 1.835 / 1.368 | 1.846 / 1.372 | 65/411 |
| 30 | permanent | 82.5% | 83.9% | 100.0% | 100.0% | 1.209 / 1.174 | 1.175 / 1.135 | 1.427 / 1.253 | 1.427 / 1.257 | 31/208 |

### Execution-policy CPU per run (ms, mean), whole run including repairs

| Method | 10 robots | 20 robots | 30 robots |
|---|---|---|---|
| Naive (clock) | 1.7 | 2.1 | 2.9 |
| Naive + stop-if-blocked | 2.3 | 3.3 | 4.6 |
| TPG | 2.4 | 3.9 | 6.8 |
| BTPG | 2.6 | 4.6 | 8.6 |
| TPG + repair | 13.4 | 61.8 | 303.8 |
| BTPG + repair | 13.5 | 62.1 | 294.0 |
