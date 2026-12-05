"""Before/after 3D MuJoCo GIF of the lifelong loop: TPG vs BTPG-max vs WinkTPG-style.

All three panels get the same orders, the same per-step delays and the same random
breakdowns (dense: 25 robots, the sweep's densest setting, by default). Robot colours
show the task state, broken robots are red. Counters are computed from the recorded
runs: orders delivered so far, robots that wanted to move but stood still this tick
(waiting on another robot, a delay or the window barrier), and collisions found by the
independent checker.

    python scripts/make_lifelong_gif.py > results/lifelong_gif.log
    # -> media/lifelong_mujoco.gif (+ _frame.png)
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fleetsim.lifelong_exec import STATE_NAMES, LifelongConfig, LifelongResult, run_lifelong
from fleetsim.mapf.checker import check_paths
from fleetsim.warehouse import make_warehouse

PANELS = [("tpg", "TPG, synchronous windows"),
          ("btpg_max", "BTPG-max, synchronous windows"),
          ("wink_bmax", "WinkTPG-style + BTPG-max")]

STATE_COLORS = {
    "idle": (0.62, 0.64, 0.67, 1.0),
    "to_pick": (0.18, 0.50, 0.93, 1.0),
    "picking": (0.95, 0.60, 0.29, 1.0),
    "to_drop": (0.15, 0.68, 0.38, 1.0),
    "dropping": (0.61, 0.35, 0.71, 1.0),
}


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def waiting(r: LifelongResult, t: int) -> int:
    """Robots not at their goal, not broken, that did not move from t to t+1."""
    h = r.history
    stay = h[t + 1] == h[t]
    away = h[t + 1] != r.goals[t + 1]
    return int(np.count_nonzero(stay & away & ~r.faults[t + 1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    # defaults = one cell of the lifelong sweep (results/lifelong_exec.jsonl)
    ap.add_argument("--robots", type=int, default=25)
    ap.add_argument("--p", type=float, default=0.05)
    ap.add_argument("--breakdown-rate", type=float, default=2.0)
    ap.add_argument("--duration", type=int, default=3600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--t0", type=int, default=-1,
                    help="first tick of the clip (default: 30 ticks before TPG's longest jam)")
    ap.add_argument("--ticks", type=int, default=120)
    ap.add_argument("--substeps", type=int, default=2)
    ap.add_argument("--width", type=int, default=440)
    ap.add_argument("--height", type=int, default=280)
    ap.add_argument("--out", default="media/lifelong_mujoco.gif")
    a = ap.parse_args()
    from fleetsim.viz3d import Scene, set_robots  # mujoco is optional

    wh = make_warehouse(n_chargers=max(20, a.robots))
    res: dict[str, LifelongResult] = {}
    for m, _ in PANELS:
        cfg = LifelongConfig(n_robots=a.robots, policy=m, duration=a.duration, seed=a.seed,
                             p_delay=a.p, breakdown_rate=a.breakdown_rate)
        res[m] = run_lifelong(cfg)
        r = res[m]
        print(f"{m}: {r.completed} orders in {a.duration} s ({r.throughput_per_hour:.0f}/h), "
              f"collisions {r.collisions}, deadlocks {r.deadlocks}, "
              f"waiting {r.blocked_frac:.3f}, breakdowns {r.n_breakdowns}", flush=True)
        assert check_paths(wh.rows, r.history).ok
    if a.t0 < 0:
        h = res[PANELS[0][0]].history
        still = ~(h[1:] != h[:-1]).any(axis=1)
        best, run, end = 0, 0, 0
        for t, s in enumerate(still):
            run = run + 1 if s else 0
            if run > best:
                best, end = run, t
        a.t0 = max(0, end - best - 30)
        print(f"clip starts at t = {a.t0} (TPG: longest jam {best} ticks ends at t = {end})")
    scene = Scene.create(wh, a.robots, [], a.width, a.height)
    hdr = 76
    f_title, f_small = font(16), font(14)
    t_end = min(a.t0 + a.ticks, a.duration - 1)
    frames: list[Image.Image] = []
    for t in range(a.t0, t_end):
        for s in range(a.substeps):
            alpha = s / a.substeps
            canvas = Image.new("RGB", (a.width * len(PANELS), a.height + hdr), (250, 250, 250))
            draw = ImageDraw.Draw(canvas)
            for col, (m, title) in enumerate(PANELS):
                r = res[m]
                p0, p1 = scene.world(r.history[t]), scene.world(r.history[t + 1])
                pos = (1 - alpha) * p0 + alpha * p1
                cols = [STATE_COLORS[STATE_NAMES[int(x)]] for x in r.states[t + 1]]
                set_robots(scene.model, scene.data, a.robots, pos,
                           [bool(x) for x in r.faults[t + 1]], colors=cols)
                scene.renderer.update_scene(scene.data, camera=scene.camera)
                img = np.asarray(scene.renderer.render(), dtype=np.uint8)
                canvas.paste(Image.fromarray(img), (col * a.width, hdr))
                x0 = col * a.width + 10
                done = int(r.done_curve[t + 1] - r.done_curve[a.t0])
                draw.text((x0, 6), title, fill=(20, 20, 20), font=f_title)
                draw.text((x0, 30), f"orders delivered in clip: {done:3d}", fill=(20, 20, 20),
                          font=f_small)
                w = waiting(r, t)
                draw.text((x0, 50), f"robots standing still: {w:2d}   collisions {r.collisions}",
                          fill=(200, 20, 20) if w >= a.robots // 3 else (30, 30, 30),
                          font=f_small)
            draw.text((a.width * len(PANELS) - 330, a.height + hdr - 22),
                      f"t = {t:4d} s   {a.robots} robots   red = broken down",
                      fill=(40, 40, 40), font=f_small)
            frames.append(canvas)
    scene.close()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    sample = [frames[i] for i in range(0, len(frames), max(1, len(frames) // 6))]
    strip = Image.new("RGB", (frames[0].width, frames[0].height * len(sample)))
    for i, fr in enumerate(sample):
        strip.paste(fr, (0, i * fr.height))
    ref = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    pal = [fr.quantize(palette=ref, dither=Image.Dither.NONE) for fr in frames]
    durations = [110] * len(pal)
    durations[-1] = 2500
    pal[0].save(a.out, save_all=True, append_images=pal[1:], duration=durations, loop=0,
                optimize=True)
    still = os.path.splitext(a.out)[0] + "_frame.png"
    frames[len(frames) // 2].save(still)
    print(f"wrote {a.out} ({len(frames)} frames, {os.path.getsize(a.out) / 1e6:.2f} MB), {still}")


if __name__ == "__main__":
    main()
