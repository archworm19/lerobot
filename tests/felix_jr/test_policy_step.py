"""A policy's steps over the server (`policy_step`): goals within their caps of the last reading, the joints read at
once with the wrist's newest frame, the gripper's overload relieved, refused while a motion runs. Fake hardware
behind a real local ZeroMQ socket."""

import threading

import numpy as np
import pytest

from lerobot.felix_jr.server.client import FelixClient
from lerobot.felix_jr.server.hardware import FakeArms, FakeHardware
from lerobot.felix_jr.server.motion import POLICY_ARM_CAP_DEG, POLICY_GRIPPER_CAP_UNITS
from lerobot.felix_jr.server.protocol import MotionBusyError, ServerError
from lerobot.felix_jr.server.server import RobotServer

HOME = FakeArms.HOME


@pytest.fixture
def served():
    hardware = FakeHardware()
    server = RobotServer(hardware)
    address = server.bind("tcp://127.0.0.1:*")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with FelixClient(address, timeout_s=5.0) as client:
        yield client, hardware
    server.shutdown()
    thread.join(timeout=3.0)
    server.close()


def test_goals_are_kept_within_their_caps_of_the_last_reading(served):
    client, _ = served
    far = {
        **HOME,
        "shoulder_pan.pos": HOME["shoulder_pan.pos"] + 40.0,
        "gripper.pos": HOME["gripper.pos"] + 30.0,
    }
    step = client.policy_step("right", far)
    assert step.sent["shoulder_pan.pos"] == pytest.approx(HOME["shoulder_pan.pos"] + POLICY_ARM_CAP_DEG)
    assert step.sent["gripper.pos"] == pytest.approx(HOME["gripper.pos"] + POLICY_GRIPPER_CAP_UNITS)
    assert set(step.clamped) == {"shoulder_pan.pos", "gripper.pos"}
    assert step.pos["shoulder_pan.pos"] == pytest.approx(HOME["shoulder_pan.pos"] + POLICY_ARM_CAP_DEG)
    # the next step's cap is about the new reading: it walks there in steps
    for _ in range(10):
        step = client.policy_step("right", far)
    assert step.pos["shoulder_pan.pos"] == pytest.approx(far["shoulder_pan.pos"]) and not step.clamped
    assert step.read_at > 0


def test_the_frame_comes_with_its_time_and_can_be_left_out(served):
    client, _ = served
    step = client.policy_step("right", HOME)
    assert isinstance(step.frame, np.ndarray) and step.frame.ndim == 3 and step.frame_at > 0
    step = client.policy_step("right", HOME, frame=False)
    assert step.frame is None and step.frame_at is None


def test_the_gripper_stalls_on_an_object_and_an_overload_is_relieved(served):
    client, hardware = served
    hardware.arm_backend.object_pos["right_arm"] = 20.0
    hardware.arm_backend.overload_above = 30.0
    client.policy_step("right", {**HOME, "gripper.pos": 25.0})
    step = client.policy_step("right", {**HOME, "gripper.pos": 16.0})  # (4 short: 16 % load)
    assert step.pos["gripper.pos"] == pytest.approx(20.0) and step.load_pct["gripper.pos"] == pytest.approx(
        16.0
    )
    assert not step.overload
    step = client.policy_step("right", {**HOME, "gripper.pos": 10.0})  # (10 short: 40 %, past 30: tripped)
    assert step.overload and step.pos["gripper.pos"] == pytest.approx(25.0)  # (relieved: opened 5)


def test_refused_while_a_motion_runs_and_a_motion_makes_the_next_step_read_first(served):
    client, hardware = served
    client.policy_step("right", HOME)
    hardware.arm_backend.time_scale = 1.0  # (a slow fake move)
    client.move_joints({"right_arm": {**HOME, "shoulder_pan.pos": 30.0}}, max_vel=10.0, wait=False)
    with pytest.raises(MotionBusyError):
        client.policy_step("right", HOME)
    client.stop()
    client.wait_motion(timeout_s=5.0)
    moved = client.get_state()["right_arm"]["shoulder_pan.pos"]
    step = client.policy_step("right", {**HOME, "shoulder_pan.pos": moved + 3.0})
    assert step.sent["shoulder_pan.pos"] == pytest.approx(
        moved + 3.0
    )  # (the cap about where the move left it)


def test_bad_requests_and_the_end(served):
    client, _ = served
    with pytest.raises(ServerError, match="unknown"):
        client.policy_step("middle", HOME)
    with pytest.raises(ServerError, match="outside"):
        client.policy_step("right", {**HOME, "gripper.pos": 140.0})
    client.policy_step("right", HOME)
    client.policy_end("right")
    client.policy_end()
