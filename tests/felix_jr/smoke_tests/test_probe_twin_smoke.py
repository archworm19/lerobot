"""The probe session's frames rendered in the training's renderer (`sim2real/probe_twin.py`), on Warp's CPU device.

A spot of synthetic frames of the target sheet (`test_probe_session`'s), the arm at a reachable pose: each frame's
twins rendered (one a look), the simulator's pinch frame at the real one's (the same model and joints).
"""

import numpy as np
import pytest

pytest.importorskip("mjlab")
pytest.importorskip("pinocchio")

from test_probe_session import PYRI, ROOT_FROM_SHEET, sheet_frame  # noqa: E402
from test_target_sheet import DPI  # noqa: E402

from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel, pinch_frame  # noqa: E402
from lerobot.felix_jr.harness import api  # noqa: E402
from lerobot.felix_jr.sim2real import probe_session as ps, probe_twin as pt, target_sheet as ts  # noqa: E402

POSE = {  # (probe3_cyl50_sheet's v04 at spot 2)
    "shoulder_pan.pos": -23.0,
    "shoulder_lift.pos": -52.0,
    "elbow_flex.pos": 56.0,
    "wrist_flex.pos": 32.0,
    "wrist_roll.pos": -83.0,
    "gripper.pos": 42.0,
}


def test_the_twins_are_rendered_at_the_frames_joints():
    model = XleRobotModel.load(api.MODEL)
    page = ts.render(45.0, dpi=DPI)
    views = []
    for eye in [(-0.18, 0.03, 0.09), (-0.15, -0.04, 0.07)]:
        v = sheet_frame(ROOT_FROM_SHEET, eye, page)
        v.arm_pose = dict(POSE)
        v.root_from_pinch = model.frame_pose(pinch_frame("right"), model.joint_vector({"right": POSE}))
        views.append(v)
    record = ps.Placement(1, (0.25, -0.12), PYRI, 1.0)
    record.labels, record.views = ["v01", "v02"], views
    frames, missed = ps.frames_of([record])
    assert len(frames) == 2 and missed == 0
    rgb, obs, miss = pt.render_spot([record], frames, 0, looks=2, device="cpu")
    assert rgb.shape == (4, 168, 224, 3) and rgb.std() > 5  # (a picture, not a blank)
    # (the actor's observation: the robot still at the frame's joints, each look's the same but for its noise)
    assert obs.shape[0] == 4 and np.isfinite(obs).all() and np.allclose(obs[0, :5], obs[1, :5], atol=0.01)
    # (the frame's pose, not the reset's: the joints relative to the simulator's rest pose, as the actor sees them)
    from lerobot.felix_jr.sim2real.robot_student import Observer

    expected = Observer(model)(dict(POSE), {}, 0.0)[:5]
    assert np.allclose(obs[0, :5], expected, atol=0.005)
    assert miss < 1e-4  # (the simulator's pinch frame at the frame's joints: the same model)
