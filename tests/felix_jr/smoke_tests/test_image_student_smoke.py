"""The image student in the closed loop (`probe_loop`'s `prior_only` inputs and `_image_student_policy`) on Warp's CPU
device: an untrained student, a stand-in for DINOv2, two worlds, a few steps; it reads the rendered frame, the actor's
own columns and the head camera's simulated fit, and leaves the observation as it is."""

import pytest

pytest.importorskip("mjlab")
pytest.importorskip("pinocchio")
torch = pytest.importorskip("torch")
from test_start_pool_smoke import _pool  # noqa: E402
from torch import nn  # noqa: E402

from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel  # noqa: E402
from lerobot.felix_jr.harness import api  # noqa: E402
from lerobot.felix_jr.sim2real.image_student import ImageStudent, proprio_columns  # noqa: E402
from lerobot.felix_jr.sim2real.probe_loop import Inputs, _image_student_policy, run, term_slices  # noqa: E402
from lerobot.felix_jr.sim2real.probe_train import DIM, PATCH, REFINE_BLOCKS  # noqa: E402
from lerobot.felix_jr.sim2real.render_bench import camera_cfg  # noqa: E402
from lerobot.felix_jr.sim2real.videos import make_video_env  # noqa: E402


class TinyDino(nn.Module):
    """DINOv2's `get_intermediate_layers` in shape: each patch's mean colour, a fixed linear map to DIM."""

    def __init__(self) -> None:
        super().__init__()
        self.map = nn.Linear(3, DIM)

    def get_intermediate_layers(self, x, n, return_class_token=True, norm=True):
        p = nn.functional.avg_pool2d(x, PATCH).flatten(2).transpose(1, 2)
        tokens = self.map(p)
        return [(tokens, tokens.mean(dim=1)) for _ in n]


def test_the_image_student_drives_from_the_frame(tmp_path):
    pool = tmp_path / "pool.npz"
    _pool(XleRobotModel.load(api.MODEL)).save(pool)
    env, wrapped = make_video_env({"pool": str(pool)}, 2, "cpu", pool, sensors=(camera_cfg(224, 168),))
    terms = {k: [s.start, s.stop] for k, s in term_slices(env).items()}
    width = max(b for _, b in terms.values())
    cols = proprio_columns(terms, width)
    student = ImageStudent(len(cols), env.action_manager.total_action_dim, (12, 16)).eval()
    info = {"columns": cols.tolist(), "size": [224, 168], "blocks": list(REFINE_BLOCKS)}
    inputs = Inputs("prior_only", env, None, noise_m=0.0)
    assert inputs(torch.ones(2, dtype=torch.bool)) is None and inputs.prior_now.shape == (2, 8)
    policy = _image_student_policy(student, info, env, inputs, TinyDino())
    r = run(env, wrapped, policy, inputs, 0, steps=3)
    assert 0.0 <= r["all"]["held_at_end"] <= 1.0
