"""The probe's views moved on the GPU at each reset (`mjlab_env.ViewNoise`), on Warp's CPU device: an attack start's
gripper moved by the offset asked for (back along its axis, up), through the start's own Jacobian; the other starts
left as the pool has them."""

import numpy as np
import pytest

pytest.importorskip("mjlab")
pytest.importorskip("pinocchio")
torch = pytest.importorskip("torch")

from test_start_pool_smoke import _pool  # noqa: E402

from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel, pinch_frame  # noqa: E402
from lerobot.felix_jr.harness import api  # noqa: E402
from lerobot.felix_jr.sim2real import mjlab_env as me, mjlab_task as task, robot  # noqa: E402
from lerobot.felix_jr.sim2real.pool_reset import pool_reset  # noqa: E402

BACK, UP = 0.02, 0.015  # (m: small, as the map is first order)


def test_an_attack_start_s_gripper_moves_by_the_offset_and_the_rest_stay(tmp_path):
    model = XleRobotModel.load(api.MODEL)
    path = tmp_path / "pool.npz"
    _pool(model).save(path)
    noise = {"mean_m": (-BACK, 0.0, UP), "std_m": (0.0, 0.0, 0.0), "joint_std_deg": (0.0,)}
    cfg = me.env_cfg(model, num_envs=8, start_pool=path, randomize=False, view_noise=noise)
    env = me.make_env(cfg, "cpu")
    env.reset()
    term = pool_reset(env)
    pos, _ = task.pinch_pose(env)
    m = env.sim.mj_model
    adr = [int(m.joint(f"robot/{j}").qposadr[0]) for j in robot.JOINTS]
    moved_any = False
    for w in range(env.num_envs):
        row = int(term.rows[w])
        q0 = term.qpos[row].cpu().numpy()
        readings = {f"{j}.pos": float(np.degrees(q0[a])) for j, a in zip(robot.JOINTS, adr, strict=True)}
        start = model.frame_pose(pinch_frame("right"), model.joint_vector({"right": readings}))
        move = pos[w].cpu().numpy() - start[:3, 3]
        if term.pool.pool[row] == "attack":
            moved_any = True
            asked = -BACK * start[:3, 2] + UP * np.array([0.0, 0.0, 1.0])
            assert np.linalg.norm(move - asked) < 0.004, (w, move, asked)  # (first order: within a few mm)
        else:
            assert np.linalg.norm(move) < 1e-4, (w, term.pool.pool[row], move)
    assert moved_any, "no world drew an attack start (8 worlds, 4 starts): draw again"
    env.close()
