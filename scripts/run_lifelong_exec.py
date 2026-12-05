"""Lifelong loop with delay-robust execution policies -> results/lifelong_exec.jsonl.

Sweeps robot density x delay probability x seeds for every policy in
``fleetsim.lifelong_exec.POLICIES`` (same orders, delays and breakdowns per cell).
Resumable. Progress goes to stdout (redirect to results/lifelong_exec.log).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from fleetsim.lifelong_exec import POLICIES, LifelongConfig, run_lifelong


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30])
    ap.add_argument("--probs", type=float, nargs="+", default=[0.05, 0.2])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--duration", type=int, default=3600)
    ap.add_argument("--breakdown-rate", type=float, default=2.0)
    ap.add_argument("--out", default="results/lifelong_exec.jsonl")
    a = ap.parse_args()
    out = Path(a.out)
    done: set[tuple[int, float, int, str]] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            c = r["config"]
            done.add((c["n_robots"], c["p_delay"], c["seed"], c["policy"]))
    t0 = time.perf_counter()
    with out.open("a") as f:
        for n in a.sizes:
            for p in a.probs:
                for s in range(a.seeds):
                    for pol in POLICIES:
                        if (n, p, s, pol) in done:
                            continue
                        cfg = LifelongConfig(n_robots=n, policy=pol, duration=a.duration,
                                             seed=s, p_delay=p,
                                             breakdown_rate=a.breakdown_rate)
                        r = run_lifelong(cfg)
                        f.write(json.dumps(r.summary()) + "\n")
                        f.flush()
                        print(f"[{time.perf_counter() - t0:7.0f}s] n={n:2d} p={p:.2f} seed={s} "
                              f"{pol:10s} thr={r.throughput_per_hour:6.1f}/h "
                              f"lat={r.mean_latency_s:6.1f}s coll={r.collisions} "
                              f"deadlocks={r.deadlocks} freeze={r.longest_freeze} "
                              f"replans={r.replans} wait={r.blocked_frac:.3f} "
                              f"wall={r.wall_s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
