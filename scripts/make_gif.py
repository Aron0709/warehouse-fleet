"""Record a simulation and render media/fleet.gif (+ a PNG still for inspection)."""

from __future__ import annotations

import argparse
import os

from fleetsim.sim import SimConfig, Simulator
from fleetsim.viz import render_gif

NAMES = {"cbs": "CBS", "bcbs": "bounded-suboptimal CBS (w=1.2)", "prioritized": "prioritized A*"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--robots", type=int, default=20)
    p.add_argument("--planner", default="bcbs")
    p.add_argument("--allocator", default="hungarian")
    p.add_argument("--start", type=int, default=120)
    p.add_argument("--frames", type=int, default=240)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--out", default="media/fleet.gif")
    a = p.parse_args()
    cfg = SimConfig(n_robots=a.robots, planner=a.planner, allocator=a.allocator,
                    duration=a.start + a.frames, record=True, planner_time_limit=0.5)
    sim = Simulator(cfg)
    res = sim.run()
    frames = res.frames[a.start: a.start + a.frames]
    title = (f"{a.robots} robots | {NAMES.get(a.planner, a.planner)} + "
             f"{a.allocator} allocation | 900 orders/h")
    still = os.path.splitext(a.out)[0] + "_frame.png"
    n = render_gif(sim.wh, frames, a.out, title, fps=a.fps, still_path=still)
    print(f"wrote {a.out}: {n} frames, {os.path.getsize(a.out) / 1e6:.2f} MB; still {still}; "
          f"collisions={res.collisions}")


if __name__ == "__main__":
    main()
