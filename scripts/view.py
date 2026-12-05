"""Live 3D MuJoCo viewer: play a lifelong warehouse run (orders, delays, breakdowns).

The run is simulated first (a few seconds), then played back in MuJoCo's interactive
viewer: drag to orbit, right-drag to pan, scroll to zoom, close the window to quit.
Robot colours show the task state (grey idle, blue to pick, orange picking, green to
drop, purple dropping); broken robots are red. The independent collision checker runs
on the whole trajectory before playback, and a progress line is printed to
the terminal once per simulated minute.

    pip install -e ".[sim3d]"
    mjpython scripts/view.py --robots 25 --policy wink        # macOS (needs mjpython)
    python scripts/view.py --robots 25 --policy tpg            # Linux / Windows

``--no-viewer`` plays the same loop without opening a window (a smoke test).
"""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np

from fleetsim.lifelong_exec import POLICIES, STATE_NAMES, LifelongConfig, run_lifelong
from fleetsim.viz3d import build_mjcf, set_robots, world_xy
from fleetsim.warehouse import make_warehouse

STATE_COLORS = {
    "idle": (0.62, 0.64, 0.67, 1.0),
    "to_pick": (0.18, 0.50, 0.93, 1.0),
    "picking": (0.95, 0.60, 0.29, 1.0),
    "to_drop": (0.15, 0.68, 0.38, 1.0),
    "dropping": (0.61, 0.35, 0.71, 1.0),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--robots", type=int, default=25)
    ap.add_argument("--policy", choices=POLICIES, default="wink")
    ap.add_argument("--duration", type=int, default=900, help="simulated seconds")
    ap.add_argument("--p", type=float, default=0.1, help="per-step delay probability")
    ap.add_argument("--breakdown-rate", type=float, default=4.0,
                    help="breakdowns per robot-hour")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=4.0, help="simulated seconds per real second")
    ap.add_argument("--substeps", type=int, default=6, help="interpolated frames per tick")
    ap.add_argument("--no-viewer", action="store_true", help="run headless (smoke test)")
    a = ap.parse_args()

    wh = make_warehouse(n_chargers=max(20, a.robots))
    cfg = LifelongConfig(n_robots=a.robots, policy=a.policy, duration=a.duration, seed=a.seed,
                         p_delay=a.p, breakdown_rate=a.breakdown_rate)
    t0 = time.perf_counter()
    res = run_lifelong(cfg)
    print(f"simulated {a.duration} s with {a.robots} robots, policy {a.policy} in "
          f"{time.perf_counter() - t0:.1f} s: {res.completed} orders "
          f"({res.throughput_per_hour:.0f}/h), collisions {res.collisions}, "
          f"deadlocks {res.deadlocks}, breakdowns {res.n_breakdowns}")

    model = mujoco.MjModel.from_xml_string(build_mjcf(wh, a.robots, []))
    data = mujoco.MjData(model)
    hist, states, faults = res.history, res.states, res.faults
    n_ticks = hist.shape[0] - 1
    dt = 1.0 / (a.speed * a.substeps)

    def show(t: int, alpha: float) -> None:
        p0, p1 = world_xy(wh, hist[t]), world_xy(wh, hist[min(t + 1, n_ticks)])
        pos = (1 - alpha) * p0 + alpha * p1
        cols = [STATE_COLORS[STATE_NAMES[int(s)]] for s in states[min(t + 1, n_ticks)]]
        set_robots(model, data, a.robots, pos, [bool(x) for x in faults[min(t + 1, n_ticks)]],
                   colors=cols)

    if a.no_viewer:
        for t in range(n_ticks):
            for s in range(a.substeps):
                show(t, s / a.substeps)
        print(f"played {n_ticks} ticks headless")
        return

    from mujoco import viewer as mj_viewer

    with mj_viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = [(wh.width - 1) / 2, (wh.height - 1) / 2, 0.0]
        v.cam.distance = 26.0
        v.cam.elevation = -60.0
        v.cam.azimuth = 90.0
        t = 0
        while v.is_running() and t < n_ticks:
            for s in range(a.substeps):
                frame_start = time.perf_counter()
                with v.lock():
                    show(t, s / a.substeps)
                v.sync()
                rest = dt - (time.perf_counter() - frame_start)
                if rest > 0:
                    time.sleep(rest)
            if t % 60 == 0:
                broken = int(np.count_nonzero(faults[t + 1]))
                print(f"t={t:4d}s  orders done {int(res.done_curve[t + 1]):4d}  "
                      f"broken {broken}")
            t += 1
        while v.is_running():  # keep the last frame on screen until the window is closed
            time.sleep(0.05)


if __name__ == "__main__":
    main()
