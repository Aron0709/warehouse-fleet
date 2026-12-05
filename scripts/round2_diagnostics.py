"""Reproduce the round-2 failures quoted in the README ("what failed and how I fixed it").

    python scripts/round2_diagnostics.py > results/round2_diagnostics.log

1. BTPG-max with single pairs vs pair groups (runs), on the cached one-shot plans.
2. Lifelong loop, 20 robots: prioritized window planner with a fixed seed and no
   fallback (first version) vs. varying seed + CBS fallback.
3. Windowed (WinkTPG-style) execution without / with the no-progress fallback on the
   case Hypothesis found (8 robots, one robot dies at t = 1).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from fleetsim.execution import Breakdown, sample_disturbances
from fleetsim.execution.btpg_max import _eligible, find_bidirectional, group_pairs
from fleetsim.execution.executors import _completion
from fleetsim.execution.tpg import TemporalPlanGraph
from fleetsim.execution.windowed import WindowedTPGPolicy
from fleetsim.lifelong_exec import LifelongConfig, run_lifelong
from fleetsim.mapf import check_paths, prioritized_plan
from fleetsim.warehouse import make_warehouse


def btpg_max_units() -> None:
    plans = json.loads(Path("results/btpg_max_plans.json").read_text())
    by_n: dict[int, list[tuple[int, int, int, int, int, int]]] = {}
    for key, e in plans.items():
        if e["paths"] is None:
            continue
        n = int(key.split("/")[0])
        g = TemporalPlanGraph(e["paths"])
        single = find_bidirectional(g, grouped=False)
        groups = group_pairs(g)
        chosen = find_bidirectional(g)
        by_n.setdefault(n, []).append((
            len(g.pairs), sum(_eligible(g, [p]) for p in g.pairs), len(single),
            sum(_eligible(g, grp) for grp in groups), len(chosen),
            sum(len(grp) for grp in chosen)))
    print("== 1. BTPG-max: single pairs vs runs of pairs (mean per instance)")
    print("robots instances pairs eligible_pairs chosen_pairs(single) eligible_groups "
          "chosen_groups pairs_in_chosen_groups")
    for n in sorted(by_n):
        a = np.array(by_n[n], dtype=float).mean(axis=0)
        print(f"{n:6d} {len(by_n[n]):9d} " + " ".join(f"{x:.1f}" for x in a))


def lifelong_retry() -> None:
    print("\n== 2. Lifelong, 20 robots, p = 0.05, seed 0, policy btpg (synchronous windows)")
    for retry in (False, True):
        r = run_lifelong(LifelongConfig(n_robots=20, policy="btpg", seed=0, p_delay=0.05,
                                        planner_retry=retry))
        print(f"planner_retry={retry}: throughput {r.throughput_per_hour:.0f}/h, deadlock "
              f"episodes {r.deadlocks}, longest freeze {r.longest_freeze} ticks, planner "
              f"failures {r.plan_failures} of {r.replans} replans, collisions {r.collisions}")


def wink_livelock() -> None:
    print("\n== 3. Windowed execution, 8 robots, seed 28, p = 0.2422, robot dies at t = 1")
    wh = make_warehouse()
    n, seed, p = 8, 28, 0.24224001365854236
    rng = random.Random(seed)
    cells = rng.sample(wh.free_cells, 2 * n)
    paths = prioritized_plan(wh, cells[:n], cells[n:], time_limit=1.0).paths
    assert paths is not None
    rng = random.Random(seed)
    t0 = rng.randrange(0, 15)
    b = Breakdown(rng.randrange(n), t0, None)
    d = sample_disturbances(n, 600, p, seed, [b])
    goals = [q[-1] for q in paths]
    for fb in (False, True):
        pol = WindowedTPGPolicy(wh, paths, goals, progress_fallback=fb)
        traj = [pol.positions()]
        for t in range(300):
            pol.step(t, d.stalled(t), d.fault(t))
            traj.append(pol.positions())
        arr = np.asarray(traj, dtype=np.int64)
        comp = _completion(arr, goals)
        live = [i for i in range(n) if i != b.robot]
        done_t = max((comp[i] or 0) for i in live) if all(
            comp[i] is not None for i in live) else None
        still = ~(arr[1:] != arr[:-1]).any(axis=1)
        longest = run = 0
        for t, s in enumerate(still):
            if done_t is not None and t >= done_t:
                break
            run = run + 1 if s else 0
            longest = max(longest, run)
        print(f"progress_fallback={fb}: all live robots at goal at t = {done_t}, longest "
              f"stretch with no robot moving {longest} ticks (execute() calls >= 40 a "
              f"deadlock), window replans {pol.replans}, full-horizon replans "
              f"{pol.full_replans}, collisions {check_paths(wh.rows, arr).n_collisions}")


if __name__ == "__main__":
    import sys

    parts = sys.argv[1:] or ["1", "2", "3"]
    if "1" in parts:
        btpg_max_units()
    if "2" in parts:
        lifelong_retry()
    if "3" in parts:
        wink_livelock()
