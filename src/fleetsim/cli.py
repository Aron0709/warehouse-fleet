"""Command-line entry point: ``fleetsim --robots 10 --planner cbs --allocator hungarian``."""

from __future__ import annotations

import argparse
import json

from .sim import PLANNERS, SimConfig, run


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run one warehouse fleet simulation.")
    p.add_argument("--robots", type=int, default=10)
    p.add_argument("--planner", choices=PLANNERS, default="bcbs")
    p.add_argument("--allocator", choices=("greedy", "hungarian"), default="hungarian")
    p.add_argument("--duration", type=int, default=3600, help="simulated seconds")
    p.add_argument("--rate", type=float, default=900.0, help="orders per hour")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--time-limit", type=float, default=0.5, help="planner budget (s)")
    a = p.parse_args(argv)
    res = run(SimConfig(n_robots=a.robots, planner=a.planner, allocator=a.allocator,
                        duration=a.duration, order_rate=a.rate, seed=a.seed,
                        horizon=a.horizon, planner_time_limit=a.time_limit))
    out = res.summary()
    out.pop("config")
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()},
                     indent=2))


if __name__ == "__main__":
    main()
