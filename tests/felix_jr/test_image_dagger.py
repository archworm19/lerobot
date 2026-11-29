"""The image student's DAgger pieces (`sim2real/image_dagger.py`): the ring buffer keeps the newest steps, the anchor
serves the recording's frames with their labels and priors."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_image_student import _recording  # noqa: E402  (the same folder)

from lerobot.felix_jr.sim2real.image_dagger import Anchor, RingBuffer  # noqa: E402


def _chunk(n, start):
    v = torch.arange(start, start + n, dtype=torch.float32)
    return {
        "frames": v.view(n, 1, 1, 1).expand(n, 2, 2, 3).to(torch.uint8),
        "proprio": v[:, None].expand(n, 3),
        "prior": v[:, None].expand(n, 8),
        "action": v[:, None].expand(n, 2),
        "cylinder": v[:, None].expand(n, 8),
        "visible": torch.ones(n, dtype=torch.bool),
    }


def test_the_ring_keeps_the_newest_steps():
    ring = RingBuffer(5, (2, 2, 3), 3, 2, pin=False)
    ring.add(_chunk(3, 0))
    assert ring.size == 3
    ring.add(_chunk(4, 3))  # (0..6 written: 0 and 1 overwritten)
    assert ring.size == 5
    assert sorted(ring.data["proprio"][:, 0].tolist()) == [2, 3, 4, 5, 6]
    s = ring.sample(50, torch.Generator().manual_seed(0))
    assert set(s["action"][:, 0].tolist()) <= {2.0, 3.0, 4.0, 5.0, 6.0}
    assert torch.equal(s["frames"][:, 0, 0, 0].float(), s["action"][:, 0])  # (a step's fields together)


def test_the_anchor_serves_the_recording(tmp_path):
    _recording(tmp_path / "bc")
    anchor = Anchor(tmp_path / "bc", np.array([0.025, 0.1]), seed=0)
    b = anchor.sample(8, np.random.default_rng(0))
    assert b["frames"].shape == (8, 168, 224, 3) and b["frames"].dtype == torch.uint8
    assert b["proprio"].shape == (8, 12) and b["prior"].shape == (8, 8) and b["action"].shape == (8, 6)
    # the action the recording's function of its frame's brightness (`_recording`): the fields of the same frames
    assert torch.allclose(b["action"][:, 0], b["frames"][:, 0, 0, 0].float() / 128 - 1, atol=0.01)
