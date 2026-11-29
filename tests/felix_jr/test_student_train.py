"""The cylinder-slot student (`sim2real/student_train.py`): the teacher's actor rebuilt from its checkpoint, the
estimate in the object's columns, the running mean over a run's frames."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lerobot.felix_jr.sim2real import student_train as st  # noqa: E402


def test_the_actor_is_the_checkpoint_s_normalizer_then_its_mlp(tmp_path):
    torch.manual_seed(0)
    mlp = {}
    sizes = (5, 7, 6, 4, 3)
    for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        mlp[f"mlp.{2 * k}.weight"], mlp[f"mlp.{2 * k}.bias"] = torch.randn(b, a), torch.randn(b)
    mean, std = torch.randn(1, 5), torch.rand(1, 5) + 0.5
    saved = {"actor_state_dict": {"obs_normalizer._mean": mean, "obs_normalizer._std": std, **mlp}}
    torch.save(saved, tmp_path / "model_0.pt")
    actor = st.Actor(5, 3, hidden=(7, 6, 4))
    actor.mean.copy_(mean.reshape(-1))
    actor.std.copy_(std.reshape(-1))
    actor.mlp.load_state_dict({k.removeprefix("mlp."): v for k, v in mlp.items()})
    x = torch.randn(4, 5)
    h = (x - mean) / (std + st.NORM_EPS)
    for k in range(3):
        h = torch.nn.functional.elu(h @ mlp[f"mlp.{2 * k}.weight"].T + mlp[f"mlp.{2 * k}.bias"])
    expected = h @ mlp["mlp.6.weight"].T + mlp["mlp.6.bias"]
    assert torch.allclose(actor(x), expected, atol=1e-5)


def _labels(n: int, held: list[int]) -> dict[str, np.ndarray]:
    """One run of `n` frames, the gripper at the origin turned 90 deg about z, the object held in frames `held`."""
    quat = np.tile([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], (n, 1))
    return {
        "round": np.zeros(n, int),
        "world": np.zeros(n, int),
        "episode": np.zeros(n, int),
        "step": np.arange(n),
        "pinch_pos": np.zeros((n, 3)),
        "pinch_quat": quat,
        "held": np.isin(np.arange(n), held).astype(int),
    }


def test_the_running_mean_averages_a_run_and_starts_again_when_grasped():
    n = 6
    est = np.tile([0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.02, 0.1], (n, 1)).astype(np.float32)
    est[:, 0] = [0.10, 0.12, 0.08, 0.10, 0.20, 0.30]
    out = st.filtered(est, _labels(n, held=[3]))
    assert np.allclose(out[:3, 0], [0.10, 0.11, 0.10], atol=1e-6)  # (the mean so far)
    assert np.allclose(out[3, 0], 0.10)  # (held: its own)
    assert np.allclose(out[4:, 0], [0.20, 0.25], atol=1e-6)  # (started again after the grasp)
    assert np.allclose(np.linalg.norm(out[:, 3:6], axis=1), 1.0)


def test_the_estimate_fills_the_object_s_columns_in_both_frames():
    n = 2
    labels = _labels(n, held=[])
    terms = {
        "joint_pos": [0, 3],
        "object_in_root": [3, 9],
        "object_in_pinch": [9, 15],
        "object_size": [15, 17],
    }
    obs = np.arange(n * 17, dtype=np.float32).reshape(n, 17)
    est = np.tile([0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.02, 0.1], (n, 1)).astype(np.float32)
    x = st.student_inputs(obs, est, labels, terms)
    assert np.array_equal(x[:, :3], obs[:, :3])  # (the robot's own readings kept)
    assert np.allclose(x[:, 9:15], est[:, :6]) and np.allclose(x[:, 15:17], est[:, 6:8])
    assert np.allclose(x[:, 3:6], [0.0, 0.1, 0.0], atol=1e-6)  # (the pinch x is the root y: turned 90 deg)
    assert np.allclose(x[:, 6:9], [0.0, 0.0, 1.0], atol=1e-6)


def test_carried_priors_move_with_the_jaws_while_held():
    """Standing, the fit stays put in the base frame; held, it keeps its place in the jaws; let go, it stays there."""
    from lerobot.felix_jr.sim2real.student_train import carried_priors

    n = 4
    pos = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0, 0.2], [0.3, 0, 0.2]])
    quat = np.tile([1.0, 0, 0, 0], (n, 1))
    root = np.tile([0.5, 0, 0, 0, 0, 1, 0.02, 0.1], (n, 1))  # (the episode's fit, as `priors` would give it)
    labels = {
        "held": np.array([0, 1, 1, 0]),
        "pinch_pos": pos,
        "pinch_quat": quat,
        "round": np.zeros(n),
        "world": np.zeros(n),
        "episode": np.zeros(n),
        "step": np.arange(n),
    }
    pinch = root.copy()
    pinch[:, :3] -= pos
    out = carried_priors(root, pinch, labels)
    np.testing.assert_allclose(out[0, :3], [0.5, 0, 0])  # standing: the base-frame fit
    np.testing.assert_allclose(out[1, :3], [0.4, 0, 0])  # grasped: its place in the jaws then
    np.testing.assert_allclose(out[2, :3], [0.4, 0, 0])  # lifted with them
    np.testing.assert_allclose(out[3, :3], [0.2, 0, 0])  # let go at (0.5, 0, 0.2): it stays there
    np.testing.assert_allclose(out[:, 6:], root[:, 6:])
