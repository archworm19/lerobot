"""The image student on the robot (`sim2real/robot_student.py`): its targets as the simulator's action term makes them,
the prior carried with the jaws, the robot's `held`, the gripper's load on the simulator's scale, shadow mode's plan."""

import numpy as np
import pytest

pytest.importorskip("cv2")

from lerobot.felix_jr.sim2real.mjlab_task import ARM_CAP_DEG, GRIPPER_STEP_UNITS  # noqa: E402
from lerobot.felix_jr.sim2real.robot_student import (  # noqa: E402
    KEYS,
    LOAD_OFFSET_PCT,
    LOAD_SLOPE,
    Observer,
    Prior,
    Targets,
    scripted_goals,
    stalled,
)

POSE = dict.fromkeys(KEYS, 0.0) | {"gripper.pos": 30.0}


def test_the_targets_step_and_stay_within_their_caps():
    t = Targets(dict(POSE))
    goals = t.step(np.array([1, -1, 0.5, 0, 0, -1.0]), POSE)
    assert goals["shoulder_pan.pos"] == pytest.approx(1.0) and goals["shoulder_lift.pos"] == pytest.approx(
        -1.0
    )
    assert goals["elbow_flex.pos"] == pytest.approx(0.5) and goals["gripper.pos"] == pytest.approx(
        30 - GRIPPER_STEP_UNITS
    )
    for _ in range(20):  # (accumulating, but within the cap of the reading, which stays put)
        goals = t.step(np.array([5.0, 0, 0, 0, 0, 0]), POSE)  # (clipped to 1)
    assert goals["shoulder_pan.pos"] == pytest.approx(ARM_CAP_DEG)


def test_the_robot_s_held_and_the_gripper_s_load_on_the_simulator_s_scale():
    assert stalled(goal=10.0, reading=20.0, load_pct=-15.0)
    assert not stalled(goal=19.0, reading=20.0, load_pct=-15.0)  # (at its goal: not pressing)
    assert not stalled(goal=10.0, reading=20.0, load_pct=-2.0)  # (no load: a free close)
    obs = Observer.__new__(Observer)
    obs.loads = "gripper"
    loads = obs.sim_loads({"gripper.pos": -(0.92 * 12.5 + 4.5), "shoulder_lift.pos": 30.0})
    assert (
        loads[5] == pytest.approx(-0.125) and loads[1] == 0.0
    )  # (the squeeze band's centre; the arm's left out)
    assert obs.sim_loads({"gripper.pos": -3.0})[5] == 0.0  # (under the fit's offset)
    obs.loads = "all"
    assert obs.sim_loads({"shoulder_lift.pos": 30.0})[1] == pytest.approx(0.3)
    assert LOAD_SLOPE == 0.92 and LOAD_OFFSET_PCT == 4.5


def test_the_prior_is_carried_with_the_jaws_once_held_and_left_where_they_let_go():
    fit = (np.array([0.3, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.02, 0.1)
    prior = Prior(fit)
    pinch = np.eye(4)
    pinch[:3, 3] = [0.3, -0.1, 0.05]
    p0 = prior(pinch, held=False)
    np.testing.assert_allclose(
        p0[:3], [0.0, 0.1, 0.0], atol=1e-9
    )  # (the centre, 5 cm up: the pinch's height)
    held = prior(pinch, held=True)
    lifted = pinch.copy()
    lifted[2, 3] += 0.05
    np.testing.assert_allclose(prior(lifted, held=True), held)  # (in the jaws: moves with them)
    after = prior(lifted, held=False)
    np.testing.assert_allclose(after[:3], held[:3], atol=1e-9)  # (let go: where the jaws left it)
    lower = pinch.copy()
    np.testing.assert_allclose(prior(lower, held=False)[:3], [0.0, 0.1, 0.05], atol=1e-9)


def test_shadow_mode_follows_the_plan():
    arm = {k: v for k, v in POSE.items() if k != "gripper.pos"}  # (a plan's poses: the arm's joints only)
    start, grasp = dict(arm), arm | {"shoulder_pan.pos": 9.0}
    lift = arm | {"shoulder_pan.pos": 9.0, "elbow_flex.pos": -6.0}
    script = scripted_goals(start, grasp, lift, steps=9)
    g = script(0, POSE, POSE, 0.0)
    assert g["shoulder_pan.pos"] == pytest.approx(3.0) and g["gripper.pos"] == 30.0
    g = script(2, g, POSE, 0.0)
    assert g["shoulder_pan.pos"] == pytest.approx(9.0)
    g = script(3, g, POSE, 0.0)  # (closing: 2 units a step)
    assert g["gripper.pos"] == pytest.approx(28.0)
    g = script(4, g, {**POSE, "gripper.pos": 26.0 + 5.0}, -15.0)  # (stalled: the lift starts next)
    g = script(5, g, POSE, -15.0)
    assert g["elbow_flex.pos"] == pytest.approx(-2.0) and g["gripper.pos"] == pytest.approx(26.0)
