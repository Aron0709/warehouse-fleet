"""Render the before/after 3D MuJoCo GIF: naive vs. reactive vs. BTPG + local repair.

Searches seeded 20-robot instances for one where a robot breaks down for good and
(a) naive clock-driven execution drives into the dead robot, (b) stop-if-blocked
execution deadlocks and (c) BTPG + local repair delivers every live robot with zero
collisions. Then renders all three executions side by side in MuJoCo -> media/robust_mujoco.gif.

Needs ``pip install -e .[sim3d]``. On a headless Linux box use ``MUJOCO_GL=egl``.
"""

from __future__ import annotations

import argparse
import os
import random

from PIL import Image, ImageDraw, ImageFont

from fleetsim.execution import ExecResult, execute, pick_breakdowns, sample_disturbances
from fleetsim.execution.disturbances import Disturbances
from fleetsim.mapf import cbs
from fleetsim.mapf.checker import CollisionReport, check_paths
from fleetsim.warehouse import Warehouse, make_warehouse

PANELS = [("naive", "Naive: follow the clock"),
          ("reactive", "Naive + stop if blocked"),
          ("btpg_repair", "BTPG + local repair")]


def find_case(wh: Warehouse, n: int, p: float, start: int
              ) -> tuple[list[list[int]], Disturbances, dict[str, ExecResult], int]:
    for k in range(start, start + 200):
        rng = random.Random(1000 * n + k)
        cells = rng.sample(wh.free_cells, 2 * n)
        plan = cbs(wh, cells[:n], cells[n:], time_limit=2.0, suboptimality=1.2)
        if plan.paths is None:
            continue
        ms = max(len(q) for q in plan.paths) - 1
        bds = pick_breakdowns(plan.paths, 1, None, k)
        dist = sample_disturbances(n, 6 * ms + 200, p, k, bds)
        res = {m: execute(m, wh, plan.paths, dist) for m, _ in PANELS}
        dead = bds[0].robot if bds else -1
        rep = check_paths(wh.rows, res["naive"].trajectory)
        hits_dead = any(dead in (i, j) for _, i, j, _ in rep.vertex)
        dx = wh.xy(int(res["naive"].trajectory[min(bds[0].start + 1, ms), dead]))[0] if bds else 0
        if (hits_dead and 6 <= dx <= wh.width - 7 and res["reactive"].deadlock
                and not res["btpg_repair"].deadlock and res["btpg_repair"].collisions == 0
                and res["btpg_repair"].repairs > 0):
            return plan.paths, dist, res, k
    raise SystemExit("no suitable instance found")


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def markers_at(wh: Warehouse, res: ExecResult, rep: CollisionReport, t: int, keep: int = 4
               ) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for tt, _, _, c in rep.vertex:
        if t - keep < tt <= t:
            x, y = wh.xy(c)
            out.append((float(x), float(wh.height - 1 - y)))
    for tt, i, _ in rep.swap:
        if t - keep < tt <= t:
            a, b = res.trajectory[tt - 1, i], res.trajectory[tt, i]
            (ax, ay), (bx, by) = wh.xy(int(a)), wh.xy(int(b))
            out.append(((ax + bx) / 2, wh.height - 1 - (ay + by) / 2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, default=20)
    ap.add_argument("--p", type=float, default=0.05)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--substeps", type=int, default=3)
    ap.add_argument("--width", type=int, default=520)
    ap.add_argument("--height", type=int, default=330)
    ap.add_argument("--out", default="media/robust_mujoco.gif")
    a = ap.parse_args()
    from fleetsim.viz3d import Scene  # mujoco is optional

    wh = make_warehouse()
    paths, dist, res, k = find_case(wh, a.robots, a.p, a.start)
    goals = [q[-1] for q in paths]
    b = dist.breakdowns[0]
    print(f"instance k={k}: robot {b.robot} dies at t={b.start}; " + ", ".join(
        f"{m}: collisions={r.collisions} deadlock={r.deadlock} done={r.n_done}/{len(r.live)} "
        f"makespan={r.makespan}" for m, r in res.items()))
    scene = Scene.create(wh, a.robots, goals, a.width, a.height)
    hdr = 54
    f_title, f_small = font(17), font(14)
    rt = res["reactive"].trajectory
    last_move = max((k for k in range(1, rt.shape[0]) if (rt[k] != rt[k - 1]).any()), default=0)
    T = max(int(res["btpg_repair"].trajectory.shape[0]) - 1 + 8, last_move + 16)
    frames: list[Image.Image] = []
    reps = {m: check_paths(wh.rows, r.trajectory) for m, r in res.items()}
    for t in range(T):
        fault = dist.fault(t)
        for s in range(a.substeps):
            alpha = s / a.substeps
            canvas = Image.new("RGB", (a.width * len(PANELS), a.height + hdr), (250, 250, 250))
            draw = ImageDraw.Draw(canvas)
            for col, (m, title) in enumerate(PANELS):
                r = res[m]
                tr = r.trajectory
                t0, t1 = min(t, tr.shape[0] - 1), min(t + 1, tr.shape[0] - 1)
                p0, p1 = scene.world(tr[t0]), scene.world(tr[t1])
                pos = (1 - alpha) * p0 + alpha * p1
                img = scene.render(pos, [bool(x) for x in fault], markers_at(wh, r, reps[m], t0))
                canvas.paste(Image.fromarray(img), (col * a.width, hdr))
                done = sum(1 for i in r.live if tr[t0, i] == goals[i])
                moved = [k for k in range(1, tr.shape[0]) if (tr[k] != tr[k - 1]).any()]
                stuck = r.deadlock and t0 >= (moved[-1] if moved else 0) + 8
                x0 = col * a.width + 10
                draw.text((x0, 6), title, fill=(20, 20, 20), font=f_title)
                c = sum(1 for x in reps[m].vertex if x[0] <= t0) + \
                    sum(1 for x in reps[m].swap if x[0] <= t0)
                line = f"collisions {c}   at goal {done}/{len(r.live)}"
                colr = (200, 20, 20) if c else (30, 30, 30)
                if stuck:
                    line += "   DEADLOCK"
                    colr = (200, 20, 20)
                draw.text((x0, 30), line, fill=colr, font=f_small)
            draw.text((a.width * len(PANELS) - 210, a.height + hdr - 22),
                      f"t = {t:3d}   red robot = broken", fill=(40, 40, 40), font=f_small)
            frames.append(canvas)
    scene.close()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    # one shared palette (built from a strip of sample frames) keeps colours stable
    sample = [frames[i] for i in range(0, len(frames), max(1, len(frames) // 6))]
    strip = Image.new("RGB", (frames[0].width, frames[0].height * len(sample)))
    for i, fr in enumerate(sample):
        strip.paste(fr, (0, i * fr.height))
    ref = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    pal = [fr.quantize(palette=ref, dither=Image.Dither.NONE) for fr in frames]
    durations = [90] * len(pal)
    durations[-1] = 2500
    pal[0].save(a.out, save_all=True, append_images=pal[1:], duration=durations, loop=0,
                optimize=True)
    still = os.path.splitext(a.out)[0] + "_frame.png"
    frames[min(len(frames) - 1, (b.start + 15) * a.substeps)].save(still)
    print(f"wrote {a.out} ({len(frames)} frames, {os.path.getsize(a.out) / 1e6:.2f} MB), {still}")


if __name__ == "__main__":
    main()
