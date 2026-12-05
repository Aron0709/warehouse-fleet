"""3D MuJoCo rendering of executed fleet trajectories (optional: ``pip install -e .[sim3d]``).

The warehouse becomes a MuJoCo scene: a floor, one box per shelf cell, low walls,
coloured pads for pick stations and chargers, and one kinematic robot per agent (a
mocap body carrying a cylinder base, a coloured top plate and a beacon). Robots are
driven by writing their interpolated (x, y) into ``data.mocap_pos``; there is no
dynamics, only rendering, so what you see is exactly the executed grid trajectory.

Broken robots turn red; red translucent spheres mark collisions (two robots in one
cell, or a swap) as found by the independent checker.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from .warehouse import CHARGER, SHELF, STATION, WALL, Warehouse

CELL = 1.0
PALETTE = [
    (0.18, 0.50, 0.93), (0.95, 0.60, 0.29), (0.15, 0.68, 0.38), (0.61, 0.35, 0.71),
    (0.10, 0.74, 0.74), (0.95, 0.77, 0.06), (0.36, 0.42, 0.85), (0.85, 0.44, 0.62),
    (0.47, 0.67, 0.19), (0.30, 0.30, 0.30),
]
BROKEN = (0.92, 0.10, 0.10, 1.0)
N_MARKERS = 12


def _xy(wh: Warehouse, c: int) -> tuple[float, float]:
    x, y = wh.xy(c)
    # grid row 0 is drawn at the far side of the floor (+y), like the 2D plots
    return x * CELL, (wh.height - 1 - y) * CELL


def build_mjcf(wh: Warehouse, n_robots: int, goals: Sequence[int]) -> str:
    w, h = wh.width * CELL, wh.height * CELL
    cx, cy = (w - CELL) / 2, (h - CELL) / 2
    geoms: list[str] = []
    for y, row in enumerate(wh.rows):
        for x, ch in enumerate(row):
            px, py = _xy(wh, wh.cell(x, y))
            if ch == SHELF:
                geoms.append(f'<geom type="box" pos="{px} {py} 0.22" size="0.47 0.47 0.22" '
                             'material="shelf"/>')
                geoms.append(f'<geom type="box" pos="{px} {py} 0.47" size="0.36 0.36 0.06" '
                             'rgba="0.80 0.64 0.42 1"/>')
            elif ch == WALL:
                geoms.append(f'<geom type="box" pos="{px} {py} 0.15" size="0.5 0.5 0.15" '
                             'rgba="0.45 0.47 0.50 1"/>')
            elif ch == STATION:
                geoms.append(f'<geom type="box" pos="{px} {py} 0.005" size="0.45 0.45 0.005" '
                             'rgba="0.20 0.70 0.35 1"/>')
            elif ch == CHARGER:
                geoms.append(f'<geom type="box" pos="{px} {py} 0.005" size="0.45 0.45 0.005" '
                             'rgba="0.95 0.80 0.20 1"/>')
    for i, g in enumerate(goals):
        px, py = _xy(wh, g)
        r, gg, b = PALETTE[i % len(PALETTE)]
        geoms.append(f'<geom type="cylinder" pos="{px} {py} 0.006" size="0.22 0.004" '
                     f'rgba="{r} {gg} {b} 0.9"/>')
    bodies: list[str] = []
    for i in range(n_robots):
        r, gg, b = PALETTE[i % len(PALETTE)]
        bodies.append(
            f'<body name="robot{i}" mocap="true" pos="0 0 0">'
            f'<geom name="base{i}" type="cylinder" pos="0 0 0.10" size="0.44 0.10" '
            f'rgba="0.12 0.13 0.15 1"/>'
            f'<geom name="top{i}" type="cylinder" pos="0 0 0.32" size="0.38 0.14" '
            f'rgba="{r} {gg} {b} 1"/>'
            f'<geom name="beacon{i}" type="sphere" pos="0 0 0.55" size="0.14" '
            f'rgba="{r} {gg} {b} 1"/>'
            '</body>')
    for k in range(N_MARKERS):
        bodies.append(f'<body name="marker{k}" mocap="true" pos="0 0 -5">'
                      f'<geom name="mk{k}" type="sphere" size="0.65" '
                      'rgba="1 0.05 0.05 0.45"/></body>')
    return f"""
<mujoco model="warehouse">
  <visual>
    <global offwidth="1600" offheight="1200"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.97 0.97 0.98" rgb2="0.90 0.91 0.93"
             width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.87 0.88"
             rgb2="0.80 0.81 0.83" width="300" height="300"/>
    <material name="floor" texture="grid" texrepeat="{wh.width} {wh.height}"/>
    <material name="shelf" rgba="0.33 0.40 0.52 1"/>
  </asset>
  <worldbody>
    <light pos="{cx} {cy} 25" dir="0 0 -1" diffuse="0.5 0.5 0.5" castshadow="true"/>
    <geom type="plane" pos="{cx} {cy} 0" size="{w / 2} {h / 2} 0.1" material="floor"/>
    {"".join(geoms)}
    {"".join(bodies)}
  </worldbody>
</mujoco>
"""


def set_robots(model: mujoco.MjModel, data: mujoco.MjData, n: int, pos: NDArray[np.float64],
               broken: Sequence[bool], markers: Sequence[tuple[float, float]] = (),
               colors: Sequence[tuple[float, float, float, float]] | None = None) -> None:
    """Move the robots (mocap bodies) to ``pos`` (n, 2), colour broken ones red, place
    collision markers, and run ``mj_forward``. Shared by the offscreen renderer and the
    live viewer (``scripts/view.py``). ``colors`` overrides the per-robot colours."""
    for i in range(n):
        data.mocap_pos[i] = [pos[i, 0], pos[i, 1], 0.0]
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"top{i}")
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"beacon{i}")
        if broken[i]:
            col = BROKEN
        elif colors is not None:
            col = colors[i]
        else:
            col = (*PALETTE[i % len(PALETTE)], 1.0)
        model.geom_rgba[gid] = col
        model.geom_rgba[bid] = col
    for k in range(N_MARKERS):
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"mk{k}")
        if k < len(markers):
            data.mocap_pos[n + k] = [markers[k][0], markers[k][1], 0.35]
            model.geom_rgba[mid, 3] = 0.45
        else:
            data.mocap_pos[n + k] = [0.0, 0.0, -5.0]
            model.geom_rgba[mid, 3] = 0.0
    mujoco.mj_forward(model, data)


def world_xy(wh: Warehouse, cells: Sequence[int]) -> NDArray[np.float64]:
    """(n, 2) world coordinates of grid cells."""
    return np.array([_xy(wh, int(c)) for c in cells], dtype=np.float64)


@dataclass
class Scene:
    wh: Warehouse
    model: mujoco.MjModel
    data: mujoco.MjData
    renderer: mujoco.Renderer
    camera: mujoco.MjvCamera
    n: int

    @classmethod
    def create(cls, wh: Warehouse, n_robots: int, goals: Sequence[int], width: int = 480,
               height: int = 300) -> Scene:
        model = mujoco.MjModel.from_xml_string(build_mjcf(wh, n_robots, goals))
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [(wh.width - 1) * CELL / 2, (wh.height - 1) * CELL / 2 - 0.6, 0.0]
        cam.distance = 24.5
        cam.elevation = -68.0
        cam.azimuth = 90.0
        return cls(wh, model, data, renderer, cam, n_robots)

    def render(self, pos: NDArray[np.float64], broken: Sequence[bool],
               markers: Sequence[tuple[float, float]] = ()) -> NDArray[np.uint8]:
        """pos: (n, 2) world (x, y) of every robot."""
        set_robots(self.model, self.data, self.n, pos, broken, markers)
        self.renderer.update_scene(self.data, camera=self.camera)
        return np.asarray(self.renderer.render(), dtype=np.uint8)

    def world(self, cells: Sequence[int]) -> NDArray[np.float64]:
        return world_xy(self.wh, cells)

    def close(self) -> None:
        self.renderer.close()
