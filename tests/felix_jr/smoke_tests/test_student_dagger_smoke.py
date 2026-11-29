"""DAgger end to end (`sim2real/student_dagger.py`) on Warp's CPU device: an untrained teacher saved to a temporary run
folder, a prior head's stand-in (it returns its prior), two worlds, two short iterations and the held-out test."""

import json
from dataclasses import asdict

import pytest

pytest.importorskip("mjlab")
pytest.importorskip("pinocchio")
torch = pytest.importorskip("torch")

from test_probe_loop_smoke import PriorProbe  # noqa: E402
from test_start_pool_smoke import _pool  # noqa: E402

from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel  # noqa: E402
from lerobot.felix_jr.harness import api  # noqa: E402
from lerobot.felix_jr.sim2real import student_dagger as sd  # noqa: E402
from lerobot.felix_jr.sim2real.render_bench import camera_cfg  # noqa: E402
from lerobot.felix_jr.sim2real.student_train import load_student, load_teacher  # noqa: E402
from lerobot.felix_jr.sim2real.train import runner_cfg  # noqa: E402
from lerobot.felix_jr.sim2real.videos import make_video_env  # noqa: E402


def test_the_student_drives_the_teacher_labels_and_the_aggregate_grows(tmp_path):
    from mjlab.rl import MjlabOnPolicyRunner

    pool = tmp_path / "pool.npz"
    _pool(XleRobotModel.load(api.MODEL)).save(pool)
    settings = {"pool": str(pool)}
    sensors = (camera_cfg(224, 168),)
    env, wrapped = make_video_env(settings, 2, "cpu", pool, sensors=sensors)
    runner = MjlabOnPolicyRunner(wrapped, asdict(runner_cfg(1, 0, "tensorboard", 1, 24)), None, "cpu")
    ckpt = tmp_path / "model_0.pt"
    runner.save(str(ckpt))
    test = make_video_env(settings, 2, "cpu", pool, sensors=sensors)
    teacher, student = load_teacher(ckpt), load_teacher(ckpt)
    std = sd.teacher_std(ckpt)
    out = tmp_path / "dagger"
    metrics = sd.dagger(
        env, wrapped, test, teacher, student, PriorProbe(), std, out,
        {"inputs": int(student.mean.shape[0]), "outputs": len(std), "heads": "none", "head": "prior"},
        iterations=2, beta=0.5, beta_iterations=1, epochs=1, batch=4, steps=3, eval_every=1,
    )  # fmt: skip
    rows = metrics["history"]
    assert [r["iteration"] for r in rows] == [0, 1, 2]
    assert [r["samples"] for r in rows[1:]] == [6, 12]  # (3 steps x 2 worlds an iteration, all kept)
    assert rows[1]["beta"] == 0.5 and rows[2]["beta"] == 0.0 and rows[2]["student_share"] == 1.0
    assert all(0.0 <= r["held_at_end"] <= 1.0 for r in rows)
    saved, info = load_student(out / "student.pt")
    assert info["filter"] == "mean" and "object_in_root" in info["actor_terms"]
    assert (out / "best.pt").is_file()
    assert json.loads((out / "metrics.json").read_text())["history"][-1]["iteration"] == 2
    # trained: the student moved off the teacher's weights
    assert not torch.allclose(saved.mlp[0].weight, teacher.mlp[0].weight)
