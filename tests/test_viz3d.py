"""The MuJoCo scene builds and the robots go where the trajectory says (no rendering).

Skipped when the optional ``sim3d`` extra (mujoco) is not installed, e.g. in CI.
"""

import pytest

mujoco = pytest.importorskip("mujoco")

from fleetsim.viz3d import N_MARKERS, build_mjcf  # noqa: E402
from fleetsim.warehouse import make_warehouse  # noqa: E402


def test_scene_builds_with_one_mocap_body_per_robot():
    wh = make_warehouse()
    model = mujoco.MjModel.from_xml_string(build_mjcf(wh, 5, wh.free_cells[:5]))
    assert model.nmocap == 5 + N_MARKERS
    data = mujoco.MjData(model)
    data.mocap_pos[2] = [3.0, 4.0, 0.0]
    mujoco.mj_forward(model, data)
    assert tuple(data.xpos[model.body("robot2").id][:2]) == (3.0, 4.0)
