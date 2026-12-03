"""Tables + plots for the robust-execution sweep: results/robust.jsonl ->
results/robust_tables.md, media/robust_delay.png, media/robust_breakdown.png."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METHODS = ["naive", "reactive", "tpg", "btpg", "tpg_repair", "btpg_repair"]
LABEL = {"naive": "Naive (clock)", "reactive": "Naive + stop-if-blocked", "tpg": "TPG",
         "btpg": "BTPG", "tpg_repair": "TPG + repair", "btpg_repair": "BTPG + repair"}
COLOR = {"naive": "#257de0", "reactive": "#f47230", "tpg": "#00b894", "btpg": "#f2a600",
         "tpg_repair": "#ee7fac", "btpg_repair": "#008a17"}
MARK = {"naive": "o", "reactive": "s", "tpg": "^", "btpg": "v", "tpg_repair": "D",
        "btpg_repair": "P"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SCEN = ["none", "transient", "permanent"]


def _style(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    rows = [json.loads(x) for x in Path("results/robust.jsonl").read_text().splitlines()]
    sizes = sorted({r["n"] for r in rows})
    probs = sorted({r["p"] for r in rows})
    by: dict[tuple, list[dict]] = defaultdict(list)
    runs: dict[tuple, dict[str, dict]] = defaultdict(dict)  # (n,k,p,scen,seed) -> method -> row
    for r in rows:
        by[(r["scenario"], r["method"])].append(r)
        runs[(r["n"], r["instance"], r["p"], r["scenario"], r["seed"])][r["method"]] = r

    def ratio(r: dict) -> float:
        return r["makespan"] / r["plan_makespan"]

    out: list[str] = []
    n_runs = len(runs)
    out.append(f"Disturbance samples: {n_runs} (each executed by all {len(METHODS)} "
               f"policies = {len(rows)} executions). Robots {sizes}, delay p {probs}.\n")
    planners = defaultdict(set)
    for r in rows:
        planners[r["planner"]].add((r["n"], r["instance"]))
    out.append("Plans: " + ", ".join(f"{k}: {len(v)} instances"
                                     for k, v in sorted(planners.items())) + "\n")

    # ---- table 1: safety + liveness per scenario x method
    out.append("### Safety and liveness (all robot counts and delay probabilities pooled)\n")
    out.append("Deadlocked = execution stopped while a live robot could still have reached "
               "its goal. Delivered = share of those robots that did. Robots whose goal was "
               "walled in by the dead robot (it died on or in front of their goal) are "
               "excluded from both, for every method alike.\n")
    out.append("| Breakdown | Method | Runs | Runs with a collision | Collisions / run "
               "| Runs deadlocked | Live robots delivered |")
    out.append("|---|---|---|---|---|---|---|")
    for s in SCEN:
        for m in METHODS:
            rs = by[(s, m)]
            if not rs:
                continue
            coll = mean(r["collisions"] for r in rs)
            anyc = mean(r["collisions"] > 0 for r in rs)
            dl = mean(r["deadlock"] for r in rs)
            dv = sum(r["n_done"] for r in rs) / sum(r["n_deliverable"]
                                                     for r in rs)
            out.append(f"| {s} | {LABEL[m]} | {len(rs)} | {pct(anyc)} | {coll:.2f} | "
                       f"{pct(dl)} | {pct(dv)} |")
    out.append("")

    # ---- table 2: delay only, makespan overhead
    out.append("### Delays only (no breakdown): cost of safety\n")
    out.append("Makespan ratio = executed makespan / planned makespan, averaged over samples "
               "where TPG and BTPG both finished (with no breakdown they always do). "
               "Naive makespans are shown for reference only; those runs collide.\n")
    out.append("| Robots | p | Naive collisions / run | Stop-if-blocked deadlocked "
               "| Naive makespan ratio | TPG makespan ratio | BTPG makespan ratio "
               "| BTPG switches / run |")
    out.append("|---|---|---|---|---|---|---|---|")
    for n in sizes:
        for p in probs:
            cells = [v for (nn, _, pp, s, _), v in runs.items()
                     if nn == n and pp == p and s == "none"]
            if not cells:
                continue
            both = [c for c in cells if c["tpg"]["makespan"] and c["btpg"]["makespan"]]
            nv = [c for c in cells if c["naive"]["makespan"]]
            out.append(
                f"| {n} | {p} | {mean(c['naive']['collisions'] for c in cells):.2f} | "
                f"{pct(mean(c['reactive']['deadlock'] for c in cells))} | "
                f"{mean(ratio(c['naive']) for c in nv):.3f} | "
                f"{mean(ratio(c['tpg']) for c in both):.3f} | "
                f"{mean(ratio(c['btpg']) for c in both):.3f} | "
                f"{mean(c['btpg']['switches'] for c in cells):.2f} |")
    out.append("")

    # ---- table 3: breakdowns
    out.append("### Breakdowns: one robot stops for 30 ticks (transient) or for good "
               "(permanent)\n")
    out.append("Delivered = share of live robots (the permanently broken one excluded) "
               "that reached their goal (walled-in goals excluded). Makespan and sum-of-costs "
               "ratios (executed / planned) are averaged over the samples in which that method "
               "finished, so for a permanent breakdown TPG/BTPG are averaged only over the "
               "easy samples where the dead robot was in nobody's way. SoC sums the "
               "completion times of delivered robots, and the planned SoC includes the "
               "broken robot, so permanent-breakdown SoC ratios are biased low.\n")
    out.append("| Robots | Breakdown | TPG delivered | BTPG delivered | TPG+repair delivered "
               "| BTPG+repair delivered | TPG makespan / SoC ratio | BTPG | TPG+repair "
               "| BTPG+repair | Global-replan fallbacks / repairs |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    tv = ["tpg", "btpg", "tpg_repair", "btpg_repair"]
    for n in sizes:
        for s in ("transient", "permanent"):
            cells = [v for (nn, _, _, ss, _), v in runs.items() if nn == n and ss == s]
            if not cells:
                continue
            dv = {m: sum(c[m]["n_done"] for c in cells)
                  / sum(c[m]["n_deliverable"] for c in cells) for m in tv}
            msr = {}
            for m in tv:
                fin = [c[m] for c in cells if c[m]["makespan"]]
                msr[m] = (f"{mean(ratio(r) for r in fin):.3f} / "
                          f"{mean(r['soc_done'] / r['plan_soc'] for r in fin):.3f}"
                          if fin else "n/a")
            reps = sum(c["btpg_repair"]["repairs"] for c in cells)
            fb = sum(c["btpg_repair"]["repair_fallbacks"] for c in cells)
            out.append(f"| {n} | {s} | " + " | ".join(pct(dv[m]) for m in tv) + " | "
                       + " | ".join(msr[m] for m in tv)
                       + f" | {fb}/{reps} |")
    out.append("")
    cpu = defaultdict(list)
    for r in rows:
        cpu[(r["method"], r["n"])].append(r["exec_cpu_s"])
    out.append("### Execution-policy CPU per run (ms, mean), whole run including repairs\n")
    out.append("| Method | " + " | ".join(f"{n} robots" for n in sizes) + " |")
    out.append("|---|" + "---|" * len(sizes))
    for m in METHODS:
        out.append(f"| {LABEL[m]} | " + " | ".join(
            f"{1000 * mean(cpu[(m, n)]):.1f}" for n in sizes) + " |")
    out.append("")
    Path("results/robust_tables.md").write_text("\n".join(out))
    print("\n".join(out))

    # ---- figure 1: delays only, x = p, one column per metric, n=20
    fig, axes = plt.subplots(len(sizes), 3, figsize=(12, 3.0 * len(sizes)), squeeze=False)
    for row, n in enumerate(sizes):
        def series(m: str, f, cond=lambda c: True, n: int = n):  # type: ignore[no-untyped-def]
            ys = []
            for p in probs:
                cs = [v for (nn, _, pp, s, _), v in runs.items()
                      if nn == n and pp == p and s == "none" and cond(v)]
                ys.append(mean(f(c[m]) for c in cs) if cs else float("nan"))
            return ys
        ax = axes[row][0]
        for m in METHODS:
            ax.plot(probs, series(m, lambda r: r["collisions"]), color=COLOR[m],
                    marker=MARK[m], ms=5, lw=2, label=LABEL[m])
        _style(ax, f"{n} robots: collisions per run", "vertex + swap events")
        ax = axes[row][1]
        for m in METHODS:
            ax.plot(probs, [100 * y for y in series(m, lambda r: r["deadlock"])],
                    color=COLOR[m], marker=MARK[m], ms=5, lw=2, label=LABEL[m])
        _style(ax, f"{n} robots: runs that deadlocked", "% of runs")
        ax = axes[row][2]
        for m in ("naive", "tpg", "btpg"):
            ax.plot(probs, series(m, ratio, lambda c: bool(c["tpg"]["makespan"]
                                                       and c["btpg"]["makespan"]
                                                       and c["naive"]["makespan"])),
                    color=COLOR[m], marker=MARK[m], ms=5, lw=2, label=LABEL[m])
        _style(ax, f"{n} robots: makespan / planned", "ratio")
        for ax in axes[row]:
            ax.set_xlabel("per-step delay probability p", fontsize=8, color=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=6, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig("media/robust_delay.png", dpi=130)

    # ---- figure 2: breakdowns, delivered % by method, grouped by n
    fig, axes2 = plt.subplots(1, 2, figsize=(12, 3.6))
    width = 0.13
    for ax, s in zip(axes2, ("transient", "permanent"), strict=True):
        for j, m in enumerate(METHODS):
            ys = []
            for n in sizes:
                cs = [v for (nn, _, _, ss, _), v in runs.items() if nn == n and ss == s]
                ys.append(100 * mean(c[m]["deadlock"] for c in cs) if cs else 0)
            xs = [i + (j - 2.5) * width for i in range(len(sizes))]
            ax.bar(xs, ys, width=width - 0.02, color=COLOR[m], label=LABEL[m])
            for x, y in zip(xs, ys, strict=True):
                if y == 0:
                    ax.text(x, 1, "0", ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_xticks(range(len(sizes)), [f"{n} robots" for n in sizes])
        _style(ax, f"{s.capitalize()} breakdown of one robot: runs deadlocked", "% of runs")
    h, lab = axes2[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=6, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig("media/robust_breakdown.png", dpi=130)


if __name__ == "__main__":
    main()
