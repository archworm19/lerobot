"""The image student's DAgger end to end (`sim2real/image_dagger.py`) on Warp's CPU device: an untrained teacher and
student, a stand-in for DINOv2, two worlds, two short iterations into a small ring buffer (it wraps), the anchor's
share from a synthetic recording, the held-out test."""

import json
from dataclasses import asdict

import numpy as np
import pytest

pytest.importorskip("mjlab")
pytest.importorskip("pinocchio")
torch = pytest.importorskip("torch")

from test_image_student_smoke import TinyDino  # noqa: E402
from test_start_pool_smoke import _pool  # noqa: E402

from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel  # noqa: E402
from lerobot.felix_jr.harness import api  # noqa: E402
from lerobot.felix_jr.sim2real import image_dagger as idg  # noqa: E402
from lerobot.felix_jr.sim2real.image_student import ImageStudent, proprio_columns  # noqa: E402
from lerobot.felix_jr.sim2real.probe_loop import term_slices  # noqa: E402
from lerobot.felix_jr.sim2real.probe_train import REFINE_BLOCKS  # noqa: E402
from lerobot.felix_jr.sim2real.render_bench import camera_cfg  # noqa: E402
from lerobot.felix_jr.sim2real.student_dagger import teacher_std  # noqa: E402
from lerobot.felix_jr.sim2real.student_train import load_teacher  # noqa: E402
from lerobot.felix_jr.sim2real.train import runner_cfg  # noqa: E402
from lerobot.felix_jr.sim2real.videos import make_video_env  # noqa: E402


def _anchor_folder(folder, terms, width, actions, n=8):
    folder.mkdir()
    np.save(folder / "frames.npy", np.zeros((n, 168, 224, 3), np.uint8))
    labels = {
        "action": np.zeros((n, actions), np.float32),
        "obs": np.zeros((n, width), np.float32),
        "in_pinch": np.tile([0.0, 0.0, 0.1, 0.0, 0.0, 1.0], (n, 1)),
        "in_root": np.tile([0.3, 0.0, 0.05, 0.0, 0.0, 1.0], (n, 1)),
        "size": np.tile([0.025, 0.1], (n, 1)),
        "visible": np.full(n, 0.1),
        "held": np.zeros(n, bool),
        "round": np.zeros(n, int),
        "world": np.zeros(n, int),
        "episode": np.zeros(n, int),
        "step": np.arange(n),
        "pinch_pos": np.tile([0.3, 0.0, 0.15], (n, 1)),
        "pinch_quat": np.tile([1.0, 0, 0, 0], (n, 1)),
    }
    np.savez(folder / "labels.npz", **labels)
    (folder / "summary.json").write_text(json.dumps({"actor_terms": terms, "action_std": [1.0] * actions}))


def test_the_image_student_drives_the_ring_fills_and_it_trains(tmp_path):
    from mjlab.rl import MjlabOnPolicyRunner

    pool = tmp_path / "pool.npz"
    _pool(XleRobotModel.load(api.MODEL)).save(pool)
    settings = {"pool": str(pool)}
    sensors = (camera_cfg(224, 168, data_types=("rgb", "segmentation")),)
    env, wrapped = make_video_env(settings, 2, "cpu", pool, sensors=sensors)
    runner = MjlabOnPolicyRunner(wrapped, asdict(runner_cfg(1, 0, "tensorboard", 1, 24)), None, "cpu")
    ckpt = tmp_path / "model_0.pt"
    runner.save(str(ckpt))
    test = make_video_env(settings, 2, "cpu", pool, sensors=sensors)
    terms = {k: [s.start, s.stop] for k, s in term_slices(env).items()}
    width = max(b for _, b in terms.values())
    cols = proprio_columns(terms, width)
    actions = env.action_manager.total_action_dim
    student = ImageStudent(len(cols), actions, (12, 16))
    saved = {"kind": "image", "proprio": len(cols), "outputs": actions, "columns": cols.tolist(), "grid": [12, 16],
             "size": [224, 168], "blocks": list(REFINE_BLOCKS), "actor_terms": terms}  # fmt: skip
    _anchor_folder(tmp_path / "bc", terms, width, actions)
    anchor = idg.Anchor(tmp_path / "bc", np.array([0.025, 0.1]), seed=0)
    before = [p.detach().clone() for p in student.parameters()]
    out = tmp_path / "dagger"
    m = idg.dagger(
        env, wrapped, test, load_teacher(ckpt), student, saved, TinyDino(), teacher_std(ckpt), out, anchor,
        iterations=2, train_steps_per_iteration=2, batch=4, anchor_share=0.5, keep_every=1, buffer_frames=8,
        steps=3, eval_every=1,
    )  # fmt: skip
    rows = m["history"]
    assert [r["iteration"] for r in rows] == [0, 1, 2]
    assert (
        rows[1]["kept"] == 6 and rows[2]["kept"] == 8
    )  # (3 steps x 2 worlds an iteration; 8 the ring's room)
    assert rows[2]["student_share"] == 1.0 and np.isfinite(rows[2]["loss"])
    assert all(0.0 <= r["held_at_end"] <= 1.0 for r in rows)
    reloaded = torch.load(out / "student.pt", weights_only=False)
    assert reloaded["kind"] == "image" and reloaded["dagger"]["keep_every"] == 1
    assert (out / "best.pt").is_file()
    assert any(not torch.equal(a, b) for a, b in zip(before, student.parameters(), strict=True))
