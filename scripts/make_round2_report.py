"""Round-2 tables and plot from results/btpg_max.jsonl and results/lifelong_exec.jsonl.

-> results/round2_tables.md, media/round2_density.png
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ONESHOT = ("tpg", "btpg", "btpg_max", "wink")
NAMES = {"tpg": "TPG", "btpg": "BTPG (online, round 1)", "btpg_max": "BTPG-max (offline)",
         "wink": "WinkTPG-style windowed", "tpg_repair": "TPG + repair",
         "btpg_max_repair": "BTPG-max + repair", "async_tpg": "async windows (no lag trigger)",
         "wink_bmax": "WinkTPG-style + BTPG-max"}
LIFE = ("tpg", "btpg", "btpg_max", "async_tpg", "wink", "wink_bmax")


def load(path: str) -> list[dict]:
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def pct(a: float, b: float) -> str:
    return f"{100.0 * (a - b) / b:+.1f}%"


def oneshot(rows: list[dict], out: list[str]) -> dict:
    by: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by[(r["n"], r["instance"], r["p"], r["scenario"], r["seed"])][r["method"]] = r
    sizes = sorted({k[0] for k in by})
    probs = sorted({k[2] for k in by})
    total = sum(1 for _ in rows)
    coll = sum(r["collisions"] for r in rows)
    out.append(f"One-shot executions: {total}, collisions found by the checker: {coll}\n")
    plot: dict = {}
    for scen in ("none", "transient"):
        out.append(f"\n### Scenario: {scen} breakdown "
                   "(mean ratio to the plan; only samples where every method finished)\n")
        out.append("| Robots | p | samples | TPG makespan | BTPG makespan | BTPG-max makespan "
                   "| Wink makespan | TPG SoC | BTPG SoC | BTPG-max SoC | Wink SoC "
                   "| BTPG-max vs TPG (SoC) | Wink vs TPG (SoC) | BTPG-max groups / rev. "
                   "per run | Wink replans / CPU-s per run | deadlocks (any method) |")
        out.append("|" + "---|" * 16)
        for n in sizes:
            for p in probs:
                keys = [k for k in by if k[0] == n and k[2] == p and k[3] == scen]
                full = [k for k in keys if all(m in by[k] and by[k][m]["soc"] is not None
                                               for m in ONESHOT)]
                dl = sum(1 for k in keys for m in ONESHOT if m in by[k] and by[k][m]["deadlock"])
                if not full:
                    continue
                ms = {m: float(np.mean([by[k][m]["makespan"] / by[k][m]["plan_makespan"]
                                        for k in full])) for m in ONESHOT}
                soc = {m: float(np.mean([by[k][m]["soc"] / by[k][m]["plan_soc"]
                                         for k in full])) for m in ONESHOT}
                bg = float(np.mean([by[k]["btpg_max"]["bidir_groups"] for k in full]))
                rv = float(np.mean([by[k]["btpg_max"]["reversed_groups"] for k in full]))
                wr = float(np.mean([by[k]["wink"]["replans"] for k in full]))
                wc = float(np.mean([by[k]["wink"]["exec_cpu_s"] for k in full]))
                plot[(scen, n, p)] = soc
                out.append(
                    f"| {n} | {p} | {len(full)} | " + " | ".join(f"{ms[m]:.3f}" for m in ONESHOT)
                    + " | " + " | ".join(f"{soc[m]:.3f}" for m in ONESHOT)
                    + f" | {pct(soc['btpg_max'], soc['tpg'])} | {pct(soc['wink'], soc['tpg'])}"
                    + f" | {bg:.1f} / {rv:.2f} | {wr:.1f} / {wc:.2f} | {dl} |")
    # permanent breakdowns: repair variants
    out.append("\n### Scenario: permanent breakdown (one robot dies; repair variants and Wink)\n")
    out.append("| Robots | method | runs | deadlocked | delivered (of deliverable) "
               "| SoC ratio (finished runs) | collisions |")
    out.append("|---|---|---|---|---|---|---|")
    for n in sizes:
        for m in ("tpg_repair", "btpg_max_repair", "wink"):
            rs = [r for r in rows if r["n"] == n and r["scenario"] == "permanent"
                  and r["method"] == m]
            if not rs:
                continue
            dlk = sum(r["deadlock"] for r in rs)
            dv = sum(r["n_done"] for r in rs) / max(1, sum(r["n_deliverable"] for r in rs))
            fin = [r["soc"] / r["plan_soc"] for r in rs if r["soc"] is not None]
            out.append(f"| {n} | {NAMES[m]} | {len(rs)} | {100 * dlk / len(rs):.1f}% | "
                       f"{100 * dv:.1f}% | {np.mean(fin):.3f} | "
                       f"{sum(r['collisions'] for r in rs)} |")
    return plot


def lifelong(rows: list[dict], out: list[str]) -> dict:
    by: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        c = r["config"]
        by[(c["n_robots"], c["p_delay"], c["policy"])].append(r)
    if not rows:
        return {}
    c0 = rows[0]["config"]
    out.append(f"\nLifelong runs: {len(rows)} x {c0['duration']} s, {c0['order_rate']:.0f} "
               f"orders/h offered, window {c0['window']}, lag {c0['lag']}, "
               f"breakdowns {c0['breakdown_rate']}/robot-h of "
               f"{c0['breakdown_min']}-{c0['breakdown_max']} s. Collisions in all runs: "
               f"{sum(r['collisions'] for r in rows)}, invalid moves: "
               f"{sum(r['invalid_moves'] for r in rows)}, deadlock episodes: "
               f"{sum(r['deadlocks'] for r in rows)}\n")
    out.append("| Robots | p | policy | seeds | throughput (orders/h) | vs TPG | mean latency (s) "
               "| standing still (robot-ticks) | replans / h | plan ms | breakdowns "
               "| deadlocks | collisions |")
    out.append("|" + "---|" * 13)
    plot: dict = {}
    for n, p in sorted({(k[0], k[1]) for k in by}):
        base = float(np.mean([r["throughput_per_hour"] for r in by.get((n, p, "tpg"), [])]
                             or [float("nan")]))
        for pol in LIFE:
            rs = by.get((n, p, pol))
            if not rs:
                continue
            thr = float(np.mean([r["throughput_per_hour"] for r in rs]))
            plot[(n, p, pol)] = thr
            out.append(
                f"| {n} | {p} | {NAMES[pol]} | {len(rs)} | {thr:.1f} | {pct(thr, base)} | "
                f"{np.mean([r['mean_latency_s'] for r in rs]):.0f} | "
                f"{np.mean([r['blocked_frac'] for r in rs]):.3f} | "
                f"{np.mean([r['replans'] for r in rs]) * 3600 / r['config']['duration']:.0f} | "
                f"{np.mean([r['plan_ms_mean'] for r in rs]):.1f} | "
                f"{sum(r['n_breakdowns'] for r in rs)} | {sum(r['deadlocks'] for r in rs)} | "
                f"{sum(r['collisions'] for r in rs)} |")
    return plot


def main() -> None:
    out = ["# Round 2: BTPG-max, WinkTPG-style windows, lifelong execution\n",
           "Generated by `scripts/make_round2_report.py` from `results/btpg_max.jsonl` and "
           "`results/lifelong_exec.jsonl`.\n", "## One-shot instances\n"]
    p1 = oneshot(load("results/btpg_max.jsonl"), out)
    out.append("\n## Lifelong loop\n")
    p2 = lifelong(load("results/lifelong_exec.jsonl"), out)
    Path("results/round2_tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sizes = sorted({k[1] for k in p1})
    for m, c in zip(ONESHOT, ("#555555", "#e08a2c", "#2c7be0", "#2ca05a"), strict=True):
        ys = [100 * (p1[("none", n, 0.3)][m] / p1[("none", n, 0.3)]["tpg"] - 1)
              for n in sizes if ("none", n, 0.3) in p1]
        ax[0].plot(sizes[:len(ys)], ys, "o-", color=c, label=NAMES[m])
    ax[0].axhline(0, color="#999999", lw=0.8)
    ax[0].set_xlabel("robots (31 x 15 warehouse)")
    ax[0].set_ylabel("sum of costs vs TPG (%)")
    ax[0].set_title("One-shot, delay p = 0.3, no breakdown")
    ax[0].legend(fontsize=8)
    ns = sorted({k[0] for k in p2})
    for pol, c in zip(LIFE, ("#555555", "#e08a2c", "#2c7be0", "#9b59b6", "#2ca05a", "#16a085"),
                      strict=True):
        ys = [p2.get((n, 0.2, pol), float("nan")) for n in ns]
        ax[1].plot(ns, ys, "o-", color=c, label=NAMES[pol])
    ax[1].set_xlabel("robots")
    ax[1].set_ylabel("orders / hour")
    ax[1].set_title("Lifelong, delay p = 0.2 + random breakdowns")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("media/round2_density.png", dpi=120)


if __name__ == "__main__":
    main()
