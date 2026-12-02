"""Render recorded simulation frames to an animated GIF (matplotlib + Pillow)."""

from __future__ import annotations

import io
from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from PIL import Image  # noqa: E402

from .mapf.checker import check_paths  # noqa: E402
from .sim import Frame  # noqa: E402
from .warehouse import Warehouse  # noqa: E402

STATE_COLORS = {
    "idle": "#9aa5b1",
    "to_pick": "#2f80ed",
    "picking": "#1b4fa0",
    "to_drop": "#f2994a",
    "dropping": "#c26a1b",
    "to_charge": "#eb5757",
    "charging": "#27ae60",
}
STATE_LABELS = {
    "idle": "idle",
    "to_pick": "to shelf",
    "picking": "picking",
    "to_drop": "to station",
    "dropping": "dropping",
    "to_charge": "low battery",
    "charging": "charging",
}


def _base_image(wh: Warehouse) -> np.ndarray:
    code = {".": 0, "#": 1, "X": 2, "S": 3, "C": 4}
    return np.array([[code[ch] for ch in row] for row in wh.rows])


def render_gif(
    wh: Warehouse,
    frames: Sequence[Frame],
    path: str,
    title: str,
    fps: int = 8,
    dpi: int = 90,
    duration_s: float | None = None,
    still_path: str | None = None,
) -> int:
    """Write ``frames`` to ``path`` (and the middle frame as a PNG to ``still_path``).

    Returns the number of frames written. The collision counter in the overlay is
    computed independently from the frames with :func:`check_paths`.
    """
    base = _base_image(wh)
    cmap = ListedColormap(["#ffffff", "#8d6e63", "#37474f", "#ffe082", "#c8e6c9"])
    images: list[Image.Image] = []
    prev_pos: list[int] | None = None
    collisions = 0
    n_done0 = frames[0].completed
    t0 = frames[0].t
    for fr in frames:
        if prev_pos is not None:
            collisions += check_paths(wh.rows, np.array([prev_pos, fr.positions])).n_collisions
        prev_pos = fr.positions
        fig, ax = plt.subplots(figsize=(wh.width * 0.28, wh.height * 0.28 + 0.75), dpi=dpi)
        fig.subplots_adjust(left=0.01, right=0.99, bottom=0.075, top=0.875)
        ax.imshow(base, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        ax.set_xticks(np.arange(-0.5, wh.width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, wh.height, 1), minor=True)
        ax.grid(which="minor", color="#eceff1", lw=0.4)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        for s in wh.stations:
            x, y = wh.xy(s)
            ax.text(x, y, "S", ha="center", va="center", fontsize=6, color="#6d4c00",
                    weight="bold")
        # pending (unassigned) orders
        if fr.pending_picks:
            xy = np.array([wh.xy(c) for c in set(fr.pending_picks)])
            ax.scatter(xy[:, 0], xy[:, 1], marker="s", s=10, c="#bdbdbd", zorder=2)
        for i, (pos, st, goal, plan, batt) in enumerate(
            zip(fr.positions, fr.states, fr.goals, fr.plans, fr.batteries, strict=True)
        ):
            col = STATE_COLORS[st]
            x, y = wh.xy(pos)
            if len(plan) > 0:
                pxy = np.array([wh.xy(pos)] + [wh.xy(c) for c in plan])
                ax.plot(pxy[:, 0], pxy[:, 1], "-", color=col, lw=1.2, alpha=0.55, zorder=3)
            if st in ("to_pick", "picking", "to_drop", "dropping"):
                gx, gy = wh.xy(goal)
                ax.scatter([gx], [gy], marker="*", s=40, c=col, edgecolors="k",
                           linewidths=0.3, zorder=4)
            ax.add_patch(plt.Circle((x, y), 0.42, color=col, ec="k", lw=0.5, zorder=5))
            ax.text(x, y, str(i), ha="center", va="center", fontsize=4.5, color="white",
                    zorder=6, weight="bold")
            # battery bar under the robot
            ax.add_patch(plt.Rectangle((x - 0.4, y + 0.45), 0.8 * batt / 100, 0.12,
                                       color="#27ae60" if batt > 30 else "#eb5757", zorder=6))
        hours = max(1, fr.t - t0) / 3600
        rate = (fr.completed - n_done0) / hours if fr.t - t0 >= 60 else float("nan")
        busy = sum(s in ("to_pick", "picking", "to_drop", "dropping") for s in fr.states)
        fig.text(0.01, 0.985, title, fontsize=8.5, weight="bold", va="top")
        fig.text(0.01, 0.935,
                 f"t = {fr.t:4d} s   orders done: {fr.completed:3d}   queue: {fr.queue:2d}   "
                 f"busy: {busy}/{len(fr.states)}   rate: "
                 f"{'--' if np.isnan(rate) else f'{rate:.0f}/h'}   collisions: {collisions}",
                 fontsize=7, va="top", family="monospace")
        handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=STATE_LABELS[k],
                              markersize=5) for k, c in STATE_COLORS.items()]
        handles.append(plt.Line2D([], [], marker="*", ls="", color="k", label="goal",
                                  markersize=5))
        handles.append(plt.Line2D([], [], marker="s", ls="", color="#bdbdbd",
                                  label="unassigned order", markersize=4))
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=5.5, frameon=False,
                   handletextpad=0.2, columnspacing=0.8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        plt.close(fig)
        buf.seek(0)
        images.append(Image.open(buf).convert("RGB"))
        if still_path is not None and len(images) == len(frames) // 2 + 1:
            images[-1].save(still_path)
    pal = [im.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for im in images]
    ms = int(1000 / fps) if duration_s is None else int(1000 * duration_s / len(pal))
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=ms, loop=0,
                optimize=True)
    return len(pal)
