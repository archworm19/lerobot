"""The image student on the robot, end to end without one (`sim2real/robot_student.py`).

The observation it builds from the robot's readings is the simulator's own for the same pose (the environment's
columns), and a whole trial runs against the fake robot through the real server (`policy_step`), in drive and shadow
modes, with an untrained student and a stand-in for DINOv2, and is saved."""

import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mjlab")
pytest.importorskip("pinocchio")
torch = pytest.importorskip("torch")

from test_image_student_smoke import TinyDino  # noqa: E402
from test_start_pool_smoke import _pool  # noqa: E402

from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel  # noqa: E402
from lerobot.felix_jr.harness import api  # noqa: E402
from lerobot.felix_jr.server.client import FelixClient  # noqa: E402
from lerobot.felix_jr.server.hardware import FakeArms, FakeHardware  # noqa: E402
from lerobot.felix_jr.server.server import RobotServer  # noqa: E402
from lerobot.felix_jr.sim2real import mjlab_env as me  # noqa: E402
from lerobot.felix_jr.sim2real.image_student import ImageStudent  # noqa: E402
from lerobot.felix_jr.sim2real.probe_loop import term_slices  # noqa: E402
from lerobot.felix_jr.sim2real.probe_train import REFINE_BLOCKS  # noqa: E402
from lerobot.felix_jr.sim2real.robot_student import (  # noqa: E402
    KEYS,
    FramePrep,
    Observer,
    Prior,
    StudentPolicy,
    run_episode,
    scripted_goals,
)

POSE = {"shoulder_pan.pos": 12.0, "shoulder_lift.pos": -60.0, "elbow_flex.pos": 70.0, "wrist_flex.pos": 40.0,
        "wrist_roll.pos": -20.0, "gripper.pos": 45.0}  # fmt: skip


def test_the_observation_is_the_simulator_s_for_the_same_pose(tmp_path):
    model = XleRobotModel.load(api.MODEL)
    path = tmp_path / "pool.npz"
    _pool(model).save(path)
    env = me.make_env(me.env_cfg(model, num_envs=1, start_pool=path, randomize=False), "cpu")
    env.reset()
    angles = me.joint_targets(model, "right", POSE)
    m, qpos, qvel = env.sim.mj_model, env.sim.data.qpos, env.sim.data.qvel
    for name in [
        *angles,
        "finger_moving_give",
        "finger_fixed_give",
    ]:  # (the give: no sensor, the observer's 0)
        joint = m.joint(f"robot/{name}")
        qpos[0, int(joint.qposadr[0])] = angles.get(name, 0.0)
        qvel[0, int(joint.dofadr[0])] = 0.0
    env.sim.forward()
    env.scene.update(0.0)
    actor = env.observation_manager.compute(update_history=True)["actor"][0].numpy()  # (else the cached one)
    cols = term_slices(env)
    ours = Observer(model)(POSE, {}, 0.0)
    np.testing.assert_allclose(ours[:8], actor[cols["joint_pos"]], atol=0.003)  # (the actor's noise: 0.002)
    np.testing.assert_allclose(ours[8:16], 0.0)  # (the first reading: no velocity yet)
    assert ours.shape == (28,)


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


def _student(tmp_path: Path) -> Path:
    s = ImageStudent(28, 6, (12, 16))
    path = tmp_path / "student.pt"
    torch.save({"kind": "image", "student": s.state_dict(), "proprio": 28, "outputs": 6, "columns": list(range(28)),
                "grid": [12, 16], "size": [224, 168], "blocks": list(REFINE_BLOCKS)}, path)  # fmt: skip
    return path


@pytest.mark.parametrize("mode", ["drive", "shadow"])
def test_a_trial_against_the_fake_robot(tmp_path, served, mode):
    client, hardware = served
    model = XleRobotModel.load(api.MODEL)
    policy = StudentPolicy(_student(tmp_path), "cpu", dino=TinyDino())
    prep = FramePrep(model.wrist_cameras["right"], policy.size)
    fit = (np.array([-0.30, 0.10, 0.0]), np.array([0.0, 0.0, 1.0]), 0.02, 0.1)
    home = dict(FakeArms.HOME)
    script = scripted_goals(home, {**home, "shoulder_pan.pos": 3.0}, {**home, "elbow_flex.pos": 90.0}, 9)
    rec, ended = run_episode(
        client, model, policy, prep, Observer(model), Prior(fit), 9, 200.0, -10.0, mode, script
    )
    assert ended == "steps"
    n = len(rec.rows["action"])
    assert (
        n == 9
        and np.stack(rec.rows["obs"]).shape == (9, 28)
        and np.stack(rec.rows["cylinder"]).shape == (9, 9)
    )
    assert len(rec.raw) == 9 and rec.inputs[0].shape == (168, 224, 3)
    sent = np.stack(rec.rows["sent"])
    if mode == "shadow":  # (the plan's arm: the pan walked to the grasp's 3 deg)
        assert sent[2, KEYS.index("shoulder_pan.pos")] == pytest.approx(3.0)
    rec.save(tmp_path / "trial")
    z = np.load(tmp_path / "trial" / "steps.npz")
    assert z["action"].shape == (9, 6) and (tmp_path / "trial" / "frames" / "0008.jpg").is_file()
    assert np.load(tmp_path / "trial" / "inputs.npy").shape == (9, 168, 224, 3)
