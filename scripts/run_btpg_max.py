"""Round-2 one-shot sweep: TPG vs online BTPG vs offline BTPG-max vs windowed (WinkTPG-style).

Same instance generator, delay model and disturbance seeds as ``run_robust.py``, plus a
density sweep up to 35 robots. Plans are computed once (CBS w=1.2, prioritized
fallback) and cached in ``results/btpg_max_plans.json`` so that reruns execute exactly
the same plans (planner budgets are CPU-time based and therefore not bit-reproducible).
Rows -> ``results/btpg_max.jsonl`` (resumable).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from fleetsim.execution import execute, pick_breakdowns, sample_disturbances
from fleetsim.mapf import cbs, prioritized_plan
from fleetsim.warehouse import make_warehouse

SCENARIOS = {"none": (0, 0), "transient": (1, 30), "permanent": (1, None)}
METHODS = ("tpg", "btpg", "btpg_max", "wink", "tpg_repair", "btpg_max_repair")


def load_plans(path: Path, sizes: list[int], instances: int) -> dict[str, dict]:
    wh = make_warehouse()
    plans: dict[str, dict] = json.loads(path.read_text()) if path.exists() else {}
    changed = False
    for n in sizes:
        for k in range(instances):
            key = f"{n}/{k}"
            if key in plans:
                continue
            rng = random.Random(1000 * n + k)
            cells = rng.sample(wh.free_cells, 2 * n)
            r = cbs(wh, cells[:n], cells[n:], time_limit=2.0, suboptimality=1.2)
            planner = "cbs_w1.2"
            if r.paths is None:
                r = prioritized_plan(wh, cells[:n], cells[n:], time_limit=5.0,
                                     max_restarts=200)
                planner = "prioritized"
            plans[key] = {"planner": planner if r.paths is not None else "none",
                          "paths": r.paths}
            changed = True
            print(f"plan n={n} k={k}: {plans[key]['planner']}", flush=True)
    if changed:
        path.write_text(json.dumps(plans))
    return plans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30, 35])
    ap.add_argument("--instances", type=int, default=12)
    ap.add_argument("--probs", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--plans", default="results/btpg_max_plans.json")
    ap.add_argument("--out", default="results/btpg_max.jsonl")
    a = ap.parse_args()
    wh = make_warehouse()
    plans = load_plans(Path(a.plans), a.sizes, a.instances)
    out = Path(a.out)
    done: set[tuple[int, int, float, str, int]] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["n"], r["instance"], r["p"], r["scenario"], r["seed"]))
    f = out.open("a")
    for n in a.sizes:
        for k in range(a.instances):
            entry = plans[f"{n}/{k}"]
            paths = entry["paths"]
            if paths is None:
                continue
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
                            if scen == "permanent" and m in ("tpg", "btpg", "btpg_max"):
                                continue  # deadlock by construction (round 1)
                            c0 = time.process_time()
                            e = execute(m, wh, paths, dist)
                            row = dict(
                                n=n, instance=k, planner=entry["planner"],
                                plan_makespan=plan_ms, plan_soc=plan_soc, p=p,
                                scenario=scen, seed=s, method=m,
                                collisions=e.collisions, deadlock=e.deadlock,
                                makespan=e.makespan, soc=e.sum_of_costs, n_done=e.n_done,
                                n_live=len(e.live), n_deliverable=len(e.deliverable),
                                steps=int(e.trajectory.shape[0] - 1),
                                switches=e.switches, bidir_groups=e.bidir_pairs,
                                reversed_groups=e.reversed_pairs, replans=e.replans,
                                repairs=e.repairs, plan_cpu_s=round(e.plan_cpu_s, 4),
                                exec_cpu_s=round(time.process_time() - c0, 4),
                            )
                            f.write(json.dumps(row) + "\n")
                        f.flush()
            print(f"n={n} k={k} {entry['planner']} makespan={plan_ms} "
                  f"exec {time.process_time() - t0:.1f} CPU-s", flush=True)
    f.close()


if __name__ == "__main__":
    main()
