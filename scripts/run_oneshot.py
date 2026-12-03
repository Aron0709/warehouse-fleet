"""One-shot MAPF benchmark (full horizon, random start/goal pairs) -> results/oneshot.json."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from fleetsim.mapf import cbs, check_paths, prioritized_plan
from fleetsim.warehouse import make_warehouse


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 15, 20])
    p.add_argument("--instances", type=int, default=25)
    p.add_argument("--time-limit", type=float, default=2.0)
    p.add_argument("--out", default="results/oneshot.json")
    a = p.parse_args()
    wh = make_warehouse()
    rows = []
    for n in a.sizes:
        for k in range(a.instances):
            rng = random.Random(1000 * n + k)
            cells = rng.sample(wh.free_cells, 2 * n)
            s, g = cells[:n], cells[n:]
            lb = int(sum(wh.dist[x, y] for x, y in zip(s, g, strict=True)))
            for name in ("prioritized", "cbs", "bcbs"):
                if name == "prioritized":
                    r = prioritized_plan(wh, s, g, time_limit=a.time_limit)
                else:
                    r = cbs(wh, s, g, time_limit=a.time_limit,
                            suboptimality=1.2 if name == "bcbs" else 1.0)
                coll = check_paths(wh.rows, r.paths).n_collisions if r.paths is not None else None
                rows.append(dict(n=n, instance=k, planner=name, ok=r.ok, cost=r.cost,
                                 lower_bound=lb, runtime_s=r.runtime_s, nodes=r.expanded,
                                 collisions=coll))
            done = [x for x in rows if x["n"] == n and x["instance"] == k]
            print(n, k, [(x["planner"], x["ok"], x["cost"]) for x in done], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
