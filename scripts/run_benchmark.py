"""Lifelong benchmark: fleet size x planner x allocator x seed -> results/lifelong.json."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

from fleetsim.sim import SimConfig, run  # noqa: E402

COST = {"cbs": 10, "bcbs": 3, "prioritized": 1}


def job(cfg: SimConfig) -> dict:
    return run(cfg).summary()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--planners", nargs="+", default=["prioritized", "bcbs", "cbs"])
    p.add_argument("--allocators", nargs="+", default=["greedy", "hungarian"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--duration", type=int, default=1800)
    p.add_argument("--rate", type=float, default=900.0)
    p.add_argument("--time-limit", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", default="results/lifelong.json")
    a = p.parse_args()
    cfgs = [SimConfig(n_robots=n, planner=pl, allocator=al, seed=s, duration=a.duration,
                      order_rate=a.rate, planner_time_limit=a.time_limit)
            for n, pl, al, s in product(a.sizes, a.planners, a.allocators, a.seeds)]
    cfgs.sort(key=lambda c: -COST[c.planner] * c.n_robots ** 2)
    # incremental: every finished run is appended to <out>.jsonl so an interrupted
    # sweep can resume without redoing finished runs
    partial = Path(a.out + "l")
    partial.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in partial.read_text().splitlines()] if partial.exists() else []

    def key(c: dict) -> tuple:
        return (c["n_robots"], c["planner"], c["allocator"], c["seed"], c["duration"],
                c["order_rate"], c["planner_time_limit"])

    done = {key(r["config"]) for r in rows}
    cfgs = [c for c in cfgs if key(vars(c)) not in done]
    print(f"{len(done)} runs already done, {len(cfgs)} to go", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, c): c for c in cfgs}
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            with partial.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            c = r["config"]
            print(f"[{time.time() - t0:6.0f}s] n={c['n_robots']:2d} {c['planner']:11s} "
                  f"{c['allocator']:9s} seed={c['seed']} thr={r['throughput_per_hour']:.0f}/h "
                  f"lat={r['mean_latency_s']:.0f}s plan={r['plan_ms_mean']:.1f}ms "
                  f"fb={r['fallbacks_prioritized']}/{r['n_plans']} coll={r['collisions']} "
                  f"wall={r['wall_s']:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    print(f"wrote {a.out} ({len(rows)} runs) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
