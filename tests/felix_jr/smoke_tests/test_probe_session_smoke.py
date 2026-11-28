"""The probe session's views planned on the calibrated arm around a rendered jar, then run through the frame taker.

`sim2real/probe_session.py` and `harness.grasping.view_poses`: the side grasp's attack point and the views around it
solved, checked (the table, the object kept clear), prepared as an execution; the execution's moves through
`ViewTaker`: a frame at each view, each pose asked.
"""

import numpy as np
import pytest

pytest.importorskip("pinocchio")
pytest.importorskip("scipy")

from test_fit_cylinder import EYE, JAR, TABLE_Z, render  # noqa: E402
from test_grasp_tools import REST  # noqa: E402

from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel  # noqa: E402
from lerobot.felix_jr.harness import api, grasping  # noqa: E402
from lerobot.felix_jr.harness.objects import Capture, Object  # noqa: E402
from lerobot.felix_jr.harness.primitives import HorizontalPlane  # noqa: E402
from lerobot.felix_jr.sim2real import probe_session as ps  # noqa: E402


def test_the_views_are_planned_and_run_through_the_taker():
    model = XleRobotModel.load(api.MODEL)
    h = api.Harness(policy=api.UNATTENDED, model=model)
    rendered = render([JAR], EYE, JAR.bottom_root[0])
    capture = Capture(rendered.scene, rendered.x_root_camera, REST, {}, 0.0)
    h.ws.add(capture, "capture")
    jar = Object("jar", {"body": JAR})
    h.ws.add(jar, "assumed", parents=(h.ws.require_id(capture),))
    found = h.call("grasp_candidates", jar, capture, arms=("right",), where=ps.SIDE_GRASPS)
    assert found.candidates, found.rejected_by_reason()
    best = ps.camera_above(model, found.candidates)
    assert best is not None
    camera = grasping.wrist_camera_position(model, "right", best.attack)
    assert camera[2] > best.attack.root_from_pinch[2, 3] + ps.CAMERA_ABOVE_M
    stage = best.claw.root_from_attack.copy()
    stage[2, 3] += ps.STAGE_UP_M
    labels = [ps.view_label(k) for k in range(len(ps.VIEWS))]
    center = JAR.bottom_root[0] + JAR.axis_root[0] * float(JAR.height[0]) / 2
    targets = ps.view_targets(best.claw.root_from_pinch, best.claw.root_from_attack, center, ps.VIEWS)
    poses, refused = grasping.view_poses(
        model,
        best,
        capture,
        [stage, *targets, stage],
        ["stage", *labels, "retreat"],
        obstacles=[HorizontalPlane(TABLE_Z)],
        keep_clear=[JAR],
    )
    kept = [label for label in poses.labels if label in labels]
    assert poses.labels[0] == "stage" and poses.labels[-1] == "retreat"
    assert len(kept) >= 10, refused  # (most of the views reachable around a side grasp)
    assert poses.ok.all()
    # every kept view keeps the arm's points 1.5 cm from the jar, and looks at it from 3-13 cm
    for label, joints, root_from_pinch in zip(poses.labels, poses.joints, poses.frames, strict=True):
        opening = grasping._opening_deg(model, "right", best.claw.open_apart)
        points = grasping.path_points(model, "right", joints, opening)
        assert np.min(JAR.surface_distance(points)) >= 0.015 - 1e-6, label
        if label in kept:
            distance = np.linalg.norm(
                np.linalg.inv(root_from_pinch)[:3, :3] @ center + np.linalg.inv(root_from_pinch)[:3, 3]
            )
            assert 0.02 < distance < 0.15, (label, distance)

    execution = h.call("prepare_execution", poses, {"start": "open"})
    asked, frames = [], []
    taker = ps.ViewTaker(
        lambda: len(frames) or frames.append(1),
        kept,
        ask=lambda q: asked.append(q) or "",
        sleep=lambda s: None,
    )
    assert all(taker(move.label) for move in execution.moves)
    assert [name for name, _ in taker.frames] == kept
    assert len(asked) == len(poses.labels)  # (each pose, not the steps between)
