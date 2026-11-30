"""The lift target and the squeeze in the mjlab environment (`mjlab_env.env_cfg(lift_target=..., squeeze=True)`) on
Warp's CPU device: each world's target drawn about its start's planned grasp, observed last in root and pinch frames,
the rewards there, the evaluation's measures, the episode's length."""

import math

import pytest

pytest.importorskip("mjlab")
pytest.importorskip("pinocchio")
torch = pytest.importorskip("torch")
import numpy as np  # noqa: E402
from test_start_pool_smoke import _pool  # noqa: E402

from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel  # noqa: E402
from lerobot.felix_jr.harness import api  # noqa: E402
from lerobot.felix_jr.sim2real import mjlab_env as me, mjlab_task as task  # noqa: E402
from lerobot.felix_jr.sim2real.mjlab_object import rotate  # noqa: E402
from lerobot.felix_jr.sim2real.pool_reset import pool_reset  # noqa: E402
from lerobot.felix_jr.sim2real.probe_loop import term_slices  # noqa: E402
from lerobot.felix_jr.sim2real.train import evaluate  # noqa: E402

LIFT = {"up_m": (0.03, 0.08), "side_m": 0.015}


def _env(tmp_path, grasps=True, **kwargs):
    model = XleRobotModel.load(api.MODEL)
    pool = _pool(model)
    if grasps:
        pool.grasp_pinch = np.array([[-0.30, 0.10 + 0.01 * k, 0.82] for k in range(len(pool))])
    path = tmp_path / "pool.npz"
    pool.save(path)
    cfg = me.env_cfg(model, num_envs=8, start_pool=path, randomize=False, object_noise_m=0.0, **kwargs)
    return me.make_env(cfg, "cpu"), pool


def test_the_target_is_drawn_about_the_grasp_observed_and_paid(tmp_path):
    from mjlab.rl import RslRlVecEnvWrapper

    env, pool = _env(tmp_path, lift_target=LIFT, squeeze=True, episode_s=1.0)
    env.reset()
    term = pool_reset(env)
    grasp = torch.as_tensor(pool.grasp_pinch, dtype=torch.float32)[term.rows]
    d = term.target - grasp
    assert (d[:, 2] >= 0.03 - 1e-6).all() and (d[:, 2] <= 0.08 + 1e-6).all()
    assert (d[:, :2].abs() <= 0.015 + 1e-6).all()
    cols = term_slices(env)
    names = list(cols)
    assert names[-2:] == ["lift_target_in_root", "lift_target_in_pinch"]  # (last: older terms' columns kept)
    actor = env.observation_manager.compute()["actor"]
    assert torch.allclose(actor[:, cols["lift_target_in_root"]], term.target, atol=1e-5)
    pos, quat = task.pinch_pose(env)
    back = pos + rotate(quat, actor[:, cols["lift_target_in_pinch"]])
    assert torch.allclose(back, term.target, atol=1e-5)
    assert {"to_target", "squeeze", "overload", "rise", "held"} <= set(env.reward_manager.active_terms)
    assert env.max_episode_length == math.ceil(1.0 / env.step_dt)  # (mjlab rounds up)
    wrapped = RslRlVecEnvWrapper(env)
    out = evaluate(env, wrapped, lambda obs: torch.zeros(8, env.action_manager.total_action_dim))
    assert 0.0 <= out["all"]["at_target_at_end"] <= out["all"]["held_at_end"] + 1e-9
    if "grip_load_held" in out:  # (the starts already holding: the grip's load while held)
        assert 0.0 <= out["grip_load_held"]["median"] < 1.0
    # a reset draws again
    first = term.target.clone()
    env.reset()
    assert not torch.allclose(first, term.target)


def test_without_a_target_the_environment_is_as_before(tmp_path):
    env, _ = _env(tmp_path, grasps=False)
    env.reset()
    assert "lift_target_in_root" not in term_slices(env)
    assert not {"to_target", "squeeze", "overload"} & set(env.reward_manager.active_terms)
    assert env.max_episode_length == math.ceil(me.EPISODE_S / env.step_dt)


def test_a_pool_without_its_grasps_is_refused(tmp_path):
    with pytest.raises(ValueError, match="add-grasps"):
        _env(tmp_path, grasps=False, lift_target=LIFT)


def test_a_checkpoint_evaluated_with_longer_episodes(tmp_path):
    """`hold_eval`: a run's checkpoint (here untrained) in its environment (the target, the squeeze), episodes as long
    as asked."""
    import json
    from dataclasses import asdict

    from mjlab.rl import MjlabOnPolicyRunner

    from lerobot.felix_jr.sim2real.hold_eval import hold_eval
    from lerobot.felix_jr.sim2real.train import runner_cfg
    from lerobot.felix_jr.sim2real.videos import make_video_env

    model = XleRobotModel.load(api.MODEL)
    pool = _pool(model)
    pool.grasp_pinch = np.array([[-0.30, 0.10 + 0.01 * k, 0.82] for k in range(len(pool))])
    path = tmp_path / "pool.npz"
    pool.save(path)
    train = tmp_path / "train"
    train.mkdir()
    settings = {"pool": str(path), "lift_target": LIFT, "squeeze": True}
    (train / "settings.json").write_text(json.dumps(settings))
    env, wrapped = make_video_env(settings, 2, "cpu", path)
    MjlabOnPolicyRunner(wrapped, asdict(runner_cfg(1, 0, "tensorboard", 1, 24)), None, "cpu").save(
        str(train / "model_0.pt")
    )
    env.close()
    out = hold_eval(train, "model_0.pt", episode_s=0.5, worlds=4, device="cpu")
    assert out["episode_s"] == 0.5 and out["worlds"] == 4 and "at_target_at_end" in out["all"]
    assert "pushes" not in out
    test = {"weight_scale": (1.0, 1.0), "at_s": 0.1, "duration_s": (0.1, 0.1)}
    out = hold_eval(train, "model_0.pt", episode_s=0.5, worlds=4, device="cpu", push_test=test)
    assert out["pushes"]["at_s"] == 0.1 and out["pushes"]["started"] >= 0
