"""Robust-execution sweep: plan once, execute under delays/breakdowns -> results/robust.jsonl.

For every (robots, instance) a one-shot MAPF plan is computed (CBS w=1.2, prioritized
fallback). Each plan is then executed by every policy in ``METHODS`` under the *same*
sampled disturbances for every (delay probability, breakdown scenario, seed).
Resumable: finished (n, instance, p, scenario, seed) cells are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from fleetsim.execution import METHODS, execute, pick_breakdowns, sample_disturbances
from fleetsim.mapf import cbs, prioritized_plan
from fleetsim.warehouse import make_warehouse

SCENARIOS = {"none": (0, 0), "transient": (1, 30), "permanent": (1, None)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30])
    ap.add_argument("--instances", type=int, default=20)
    ap.add_argument("--probs", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="results/robust.jsonl")
    a = ap.parse_args()
    wh = make_warehouse()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[int, int, float, str, int]] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["n"], r["instance"], r["p"], r["scenario"], r["seed"]))
    f = out.open("a")
    for n in a.sizes:
        for k in range(a.instances):
            rng = random.Random(1000 * n + k)
            cells = rng.sample(wh.free_cells, 2 * n)
            plan = cbs(wh, cells[:n], cells[n:], time_limit=2.0, suboptimality=1.2)
            planner = "cbs_w1.2"
            if plan.paths is None:
                plan = prioritized_plan(wh, cells[:n], cells[n:], time_limit=2.0)
                planner = "prioritized"
            if plan.paths is None:
                print(f"n={n} k={k}: no plan", flush=True)
                continue
            paths = plan.paths
            plan_ms = max(len(p) for p in paths) - 1
            plan_soc = sum(len(p) - 1 for p in paths)
            horizon = 6 * plan_ms + 200
            t0 = time.process_time()
            for p in a.probs:
                for scen, (nb, dur) in SCENARIOS.items():
                    for s in range(a.seeds):
                        if (n, k, p, scen, s) in done:
                            continue
                        seed = 1_000_000 * n + 1000 * k + 100 * s + round(100 * p)
                        bds = pick_breakdowns(paths, nb, dur, seed) if nb else []
                        dist = sample_disturbances(n, horizon, p, seed, bds)
                        for m in METHODS:
                            c0 = time.process_time()
                            e = execute(m, wh, paths, dist)
                            row = dict(
                                n=n, instance=k, planner=planner, plan_makespan=plan_ms,
                                plan_soc=plan_soc, p=p, scenario=scen, seed=s, method=m,
                                breakdowns=[(b.robot, b.start, b.duration) for b in bds],
                                collisions=e.collisions, colliding_pairs=e.colliding_pairs,
                                deadlock=e.deadlock, makespan=e.makespan,
                                soc=e.sum_of_costs, n_done=e.n_done, n_live=len(e.live),
                                n_deliverable=len(e.deliverable),
                                n_unreachable=len(e.unreachable),
                                soc_done=sum(c for c in e.completion if c is not None),
                                steps=int(e.trajectory.shape[0] - 1), switches=e.switches,
                                repairs=e.repairs, repair_fallbacks=e.repair_fallbacks,
                                repair_failures=e.repair_failures,
                                replanned_robots=e.replanned_robots,
                                exec_cpu_s=round(time.process_time() - c0, 5),
                            )
                            f.write(json.dumps(row) + "\n")
                        f.flush()
            print(f"n={n} k={k} {planner} makespan={plan_ms} "
                  f"exec {time.process_time() - t0:.1f} CPU-s", flush=True)
    f.close()


if __name__ == "__main__":
    main()
