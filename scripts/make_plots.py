"""Plots + markdown tables from results/*.json -> media/*.png, results/tables.md."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PLANNERS = ["prioritized", "bcbs", "cbs"]
LABEL = {"prioritized": "Prioritized A*", "bcbs": "CBS w=1.2", "cbs": "CBS (optimal)"}
COLOR = {"prioritized": "#257de0", "bcbs": "#f47230", "cbs": "#00b894"}
STYLE = {"greedy": "-", "hungarian": "--"}
MARK = {"greedy": "o", "hungarian": "s"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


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


def lifelong(rows: list[dict], out: Path) -> str:
    agg: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        c = r["config"]
        agg[(c["planner"], c["allocator"], c["n_robots"])].append(r)
    sizes = sorted({k[2] for k in agg})
    metrics = [
        ("throughput_per_hour", "Throughput", "orders / hour", False),
        ("mean_latency_s", "Mean order latency", "seconds (log)", True),
        ("utilization", "Robot utilization", "fraction of time on a task", False),
        ("plan_ms_mean", "Planner CPU time per replan", "ms (log)", True),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (key, title, yl, log) in zip(axes.flat, metrics, strict=True):
        for pl in PLANNERS:
            for al in ("greedy", "hungarian"):
                ys = [np.mean([r[key] for r in agg[(pl, al, n)]]) for n in sizes
                      if (pl, al, n) in agg]
                xs = [n for n in sizes if (pl, al, n) in agg]
                if xs:
                    ax.plot(xs, ys, STYLE[al], marker=MARK[al], color=COLOR[pl], lw=2,
                            ms=6, label=f"{LABEL[pl]} + {al}")
        if log:
            ax.set_yscale("log")
        ax.set_xticks(sizes)
        ax.set_xlabel("fleet size (robots)", fontsize=8, color=INK2)
        _style(ax, title, yl)
    axes[0, 0].axhline(900, color=AXIS, lw=1, ls=":")
    axes[0, 0].text(sizes[-1], 885, "demand 900/h", fontsize=7, color=INK2, va="top", ha="right")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Lifelong warehouse simulation (30 simulated min, mean of seeds)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(out / "lifelong_metrics.png", dpi=130)
    plt.close(fig)

    mins = min(r["min_battery"] for r in rows)
    charges = sum(r["charges"] for r in rows)
    lines = [f"runs: {len(rows)}, total charging trips: {charges}, lowest battery seen: "
             f"{mins:.1f}%, total collisions: {sum(r['collisions'] for r in rows)}, "
             f"invalid moves: {sum(r['invalid_moves'] for r in rows)}", "",
             "| Robots | Planner | Allocator | Throughput (orders/h) | Mean latency (s) | "
             "p90 latency (s) | Backlog at end | Utilization | Plan CPU mean / p95 (ms) | "
             "Fallback replans | Collisions |", "|" + "---|" * 11]
    for n in sizes:
        for pl in PLANNERS:
            for al in ("greedy", "hungarian"):
                rs = agg.get((pl, al, n))
                if not rs:
                    continue
                m = {k: np.mean([r[k] for r in rs]) for k in rs[0] if
                     isinstance(rs[0][k], (int, float))}
                fb = sum(r["fallbacks_prioritized"] + r["fallbacks_wait"] for r in rs)
                npl = sum(r["n_plans"] for r in rs)
                coll = sum(r["collisions"] for r in rs)
                lines.append(
                    f"| {n} | {LABEL[pl]} | {al} | {m['throughput_per_hour']:.0f} | "
                    f"{m['mean_latency_s']:.0f} | {m['p90_latency_s']:.0f} | "
                    f"{m['backlog_end']:.0f} | {m['utilization']:.2f} | "
                    f"{m['plan_ms_mean']:.1f} / {m['plan_ms_p95']:.0f} | "
                    f"{100 * fb / npl:.1f}% | {coll} |")
    return "\n".join(lines)


def oneshot(rows: list[dict], out: Path) -> str:
    sizes = sorted({r["n"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    lines = ["| Agents | Planner | Solved | Mean SoC / lower bound (on instances all solved) | "
             "Median CPU (ms) | Collisions |", "|" + "---|" * 6]
    for pl in PLANNERS:
        succ, med = [], []
        for n in sizes:
            rs = [r for r in rows if r["n"] == n and r["planner"] == pl]
            succ.append(100 * np.mean([r["ok"] for r in rs]))
            med.append(1000 * np.median([r["runtime_s"] for r in rs]))
            common = {r["instance"] for r in rows if r["n"] == n} - {
                r["instance"] for r in rows if r["n"] == n and not r["ok"]}
            ratio = [r["cost"] / r["lower_bound"] for r in rs if r["instance"] in common]
            coll = sum(r["collisions"] or 0 for r in rs)
            lines.append(f"| {n} | {LABEL[pl]} | {sum(r['ok'] for r in rs)}/{len(rs)} | "
                         + (f"{np.mean(ratio):.4f} ({len(common)} inst.)" if ratio else "n/a")
                         + f" | {med[-1]:.1f} | {coll} |")
        axes[0].plot(sizes, succ, "-o", color=COLOR[pl], lw=2, ms=6, label=LABEL[pl])
        axes[1].plot(sizes, med, "-o", color=COLOR[pl], lw=2, ms=6, label=LABEL[pl])
    _style(axes[0], "Solved within 2 s CPU", "% of instances")
    _style(axes[1], "Median planner CPU time", "ms (log)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xticks(sizes)
        ax.set_xlabel("agents (random start/goal, full horizon)", fontsize=8, color=INK2)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "oneshot_mapf.png", dpi=130)
    plt.close(fig)
    return "\n".join(lines)


def main() -> None:
    out = Path("media")
    parts = []
    jl = Path("results/lifelong.jsonl")
    if jl.exists():
        rows = [json.loads(x) for x in jl.read_text().splitlines() if x.strip()]
        parts.append("## Lifelong\n\n" + lifelong(rows, out))
    if Path("results/oneshot.json").exists():
        parts.append("## One-shot MAPF\n\n" + oneshot(json.loads(
            Path("results/oneshot.json").read_text()), out))
    Path("results/tables.md").write_text("\n\n".join(parts) + "\n")
    print("\n\n".join(parts))


if __name__ == "__main__":
    main()
