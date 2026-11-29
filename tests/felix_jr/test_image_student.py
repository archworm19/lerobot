"""The image student (`sim2real/image_student.py`): its inputs' columns, its shapes, and a training run on a synthetic
recording with a stand-in for DINOv2 (no download): the loss falls, the saved student loads back the same."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from lerobot.felix_jr.sim2real import image_student as im  # noqa: E402
from lerobot.felix_jr.sim2real.probe_train import DIM, PATCH  # noqa: E402


class TinyDino(nn.Module):
    """DINOv2's `get_intermediate_layers` in shape: each patch's mean colour, a fixed linear map to DIM."""

    def __init__(self) -> None:
        super().__init__()
        self.map = nn.Linear(3, DIM)
        for p in self.parameters():
            p.requires_grad_(False)

    def get_intermediate_layers(self, x, n, return_class_token=True, norm=True):
        p = nn.functional.avg_pool2d(x, PATCH).flatten(2).transpose(1, 2)  # (B, P, 3)
        tokens = self.map(p)
        return [(tokens + k, tokens.mean(dim=1)) for k in range(len(n))]


TERMS = {"joints": [0, 6], "object_in_root": [6, 12], "object_in_pinch": [12, 18], "last_action": [18, 24]}


def test_the_student_reads_every_column_but_the_object_s():
    cols = im.proprio_columns(TERMS, 24)
    assert cols.tolist() == list(range(6)) + list(range(18, 24))


def test_the_shapes():
    s = im.ImageStudent(proprio=12, actions=6, grid=(12, 16))
    patches = torch.randn(3, 12 * 16, DIM * 4)
    action, cyl = s(patches, torch.randn(3, 12), torch.randn(3, 8))
    assert action.shape == (3, 6) and cyl.shape == (3, 9)


def _recording(folder, n=64, worlds=4, seed=0):
    """A synthetic `probe_data` folder: the teacher's action a function of the frame's brightness (to be learned)."""
    rng = np.random.default_rng(seed)
    folder.mkdir()
    bright = rng.uniform(0, 255, n)
    frames = np.broadcast_to(bright[:, None, None, None], (n, 168, 224, 3)).astype(np.uint8)
    np.save(folder / "frames.npy", frames)
    action = np.stack([bright / 128 - 1] * 6, axis=1).astype(np.float32)
    per = n // worlds
    labels = {
        "action": action,
        "obs": rng.normal(size=(n, 24)).astype(np.float32),
        "in_pinch": np.tile([0.0, 0.0, 0.1, 0.0, 0.0, 1.0], (n, 1)),
        "in_root": np.tile([0.3, 0.0, 0.05, 0.0, 0.0, 1.0], (n, 1)),
        "size": np.tile([0.025, 0.1], (n, 1)),
        "visible": np.full(n, 0.1),
        "held": np.zeros(n, bool),
        "round": np.zeros(n, int),
        "world": np.repeat(np.arange(worlds), per),
        "episode": np.zeros(n, int),
        "step": np.tile(np.arange(per), worlds),
        "pinch_pos": np.tile([0.3, 0.0, 0.15], (n, 1)),
        "pinch_quat": np.tile([1.0, 0, 0, 0], (n, 1)),
    }
    np.savez(folder / "labels.npz", **labels)
    (folder / "summary.json").write_text(json.dumps({"actor_terms": TERMS, "action_std": [1.0] * 6}))


def test_a_training_run_learns_and_the_student_loads_back(tmp_path):
    _recording(tmp_path / "train")
    _recording(tmp_path / "test", seed=1)
    teacher = tmp_path / "model.pt"
    actor = {"obs_normalizer._mean": torch.zeros(1, 24), "obs_normalizer._std": torch.ones(1, 24)}
    widths = [24, 512, 256, 128, 6]
    for k, (a, b) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
        actor[f"mlp.{2 * k}.weight"], actor[f"mlp.{2 * k}.bias"] = torch.zeros(b, a), torch.zeros(b)
    torch.save({"actor_state_dict": actor}, teacher)
    m = im.train(
        tmp_path / "train", tmp_path / "test", teacher, tmp_path / "out", epochs=6, batch=16, lr=1e-3,
        workers=0, device="cpu", dino=TinyDino(),
    )  # fmt: skip
    rows = m["history"]
    assert rows[-1]["action"] < 0.5 * rows[0]["action"]
    assert np.isfinite(rows[-1]["test"]["action"]) and np.isfinite(rows[-1]["test"]["centre_mm_median"])
    student, info = im.load_image_student(tmp_path / "out" / "student.pt")
    assert info["columns"] == im.proprio_columns(TERMS, 24).tolist() and info["kind"] == "image"
    x = (torch.randn(2, 12 * 16, DIM * 4), torch.randn(2, 12), torch.randn(2, 8))
    saved = torch.load(tmp_path / "out" / "student.pt", weights_only=False)["student"]
    again = im.ImageStudent(12, 6, (12, 16))
    again.load_state_dict(saved)
    assert torch.allclose(student(*x)[0], again.eval()(*x)[0])
