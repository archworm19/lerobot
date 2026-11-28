"""The probe's data with what the student learns from (`sim2real/probe_data.py`): each frame's teacher action (its
mean, at the state the frame shows), the actor's observation, the episode (runs split at resets), on Warp's CPU device
with an untrained teacher saved to a temporary run folder."""

import json
from dataclasses import asdict

import numpy as np
import pytest

pytest.importorskip("mjlab")
pytest.importorskip("pinocchio")
torch = pytest.importorskip("torch")

from test_start_pool_smoke import _pool  # noqa: E402

from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel  # noqa: E402
from lerobot.felix_jr.harness import api  # noqa: E402
from lerobot.felix_jr.sim2real import probe_data  # noqa: E402
from lerobot.felix_jr.sim2real.train import runner_cfg  # noqa: E402
from lerobot.felix_jr.sim2real.videos import make_video_env  # noqa: E402


def test_each_frame_carries_the_teacher_s_action_the_actor_s_observation_and_its_episode(tmp_path):
    from mjlab.rl import MjlabOnPolicyRunner

    pool = tmp_path / "pool.npz"
    _pool(XleRobotModel.load(api.MODEL)).save(pool)
    train = tmp_path / "train"
    train.mkdir()
    settings = {"pool": str(pool)}
    (train / "settings.json").write_text(json.dumps(settings))
    env, wrapped = make_video_env(settings, 2, "cpu", pool)
    runner = MjlabOnPolicyRunner(wrapped, asdict(runner_cfg(1, 0, "tensorboard", 1, 24)), None, "cpu")
    runner.save(str(train / "model_0.pt"))
    env.close()

    out = tmp_path / "data"
    summary = probe_data.record(
        train, pool, out, "model_0.pt", worlds=2, rounds=1, steps=6, every=1, device="cpu"
    )
    labels = np.load(out / "labels.npz")
    n = summary["frames"]
    terms = summary["actor_terms"]
    width = max(stop for _, stop in terms.values())
    assert labels["obs"].shape == (n, width) and labels["action"].shape[0] == n
    assert {"object_in_pinch", "object_in_root"} <= set(terms)  # (object_size too when the sizes vary)
    assert np.isfinite(labels["action"]).all() and labels["action"].std() > 0
    assert len(summary["action_std"]) == labels["action"].shape[1]
    # the observation's object terms are the labels' truth with the actor's observation noise (`object_noise_m`: a mm
    # or so; the student swaps them for its estimate)
    sl = slice(*terms["object_in_pinch"])
    assert np.abs(labels["obs"][:, sl] - labels["in_pinch"]).max() < 0.01
    # a world's frames: consecutive steps of one episode until a reset
    for w in (0, 1):
        m = (labels["world"] == w) & (labels["episode"] == labels["episode"][labels["world"] == w][0])
        assert (np.diff(labels["step"][m]) == 1).all()
