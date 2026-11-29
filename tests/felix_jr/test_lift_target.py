"""The lift target and the squeeze (`sim2real/start_pool.py`, `pool_reset.py`, `mjlab_task.py`): each start's planned
grasp found in the bank as its sampler listed the anchors, kept in the pool's file; the squeeze's band and the overload
penalty in the simulator's load."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

from lerobot.felix_jr.sim2real import mjlab_task as task  # noqa: E402
from lerobot.felix_jr.sim2real.bank import BankConfig  # noqa: E402
from lerobot.felix_jr.sim2real.start_pool import POOLS, StartPool, grasp_pinches  # noqa: E402


def _bank(path):
    """Three placements: the first with two anchors, the second without any, the third with one."""

    def pose(x):
        m = np.eye(4)
        m[:3, 3] = [x, 0.1, 0.8]
        return m.tolist()

    lines = [{"kind": "config", "config": asdict(BankConfig())}]
    lines.append({"kind": "placement", "placement": {"index": 0}, "anchor": {"root_from_pinch": pose(0.0)},
                  "anchors": [{"root_from_pinch": pose(0.0)}, {"root_from_pinch": pose(0.01)}]})  # fmt: skip
    lines.append({"kind": "placement", "placement": {"index": 1}, "anchor": None})
    lines.append({"kind": "placement", "placement": {"index": 2}, "anchor": {"root_from_pinch": pose(0.02)}})
    path.write_text("\n".join(json.dumps(line) for line in lines))


def _pool(anchor, placements=None, grasp=None):
    n = len(anchor)
    one = {"shoulder_pan": np.zeros((n, 1))}
    return StartPool(one, one, one, np.array([POOLS[0]] * n), np.array(anchor), (0.02, 0.1, 0.08), 0.78,
                     placements, grasp_pinch=grasp)  # fmt: skip


def test_the_grasps_are_the_anchors_the_sampler_listed(tmp_path):
    _bank(tmp_path / "bank.jsonl")
    g = grasp_pinches(tmp_path / "bank.jsonl", _pool([0, 1, 2, 2]))
    np.testing.assert_allclose(g[:, 0], [0.0, 0.01, 0.02, 0.02])
    np.testing.assert_allclose(g[:, 1:], [[0.1, 0.8]] * 4)
    # a split's pool: only its placements' anchors listed (placement 2's the first)
    g = grasp_pinches(tmp_path / "bank.jsonl", _pool([0], placements=np.array([2])))
    np.testing.assert_allclose(g[:, 0], [0.02])
    with pytest.raises(ValueError, match="anchors"):
        grasp_pinches(tmp_path / "bank.jsonl", _pool([3]))


def test_the_grasps_round_trip_in_the_pool_s_file(tmp_path):
    grasp = np.arange(6.0).reshape(2, 3)
    _pool([0, 1], grasp=grasp).save(tmp_path / "p.npz")
    np.testing.assert_allclose(StartPool.load(tmp_path / "p.npz").grasp_pinch, grasp)
    _pool([0, 1]).save(tmp_path / "q.npz")  # (none: an older pool)
    assert StartPool.load(tmp_path / "q.npz").grasp_pinch is None


def _env(load):
    """The gripper's actuator force for these loads (closing is negative force)."""
    force = torch.zeros(len(load), 6)
    force[:, 5] = -torch.tensor(load) * task.STALL_NM
    return SimpleNamespace(
        sim=SimpleNamespace(data=SimpleNamespace(actuator_force=force)),
        scene={"robot": SimpleNamespace(actuator_names=["a", "b", "c", "d", "e", task.robot.GRIPPER])},
    )


def test_the_squeeze_pays_the_band_and_the_overload_costs_past_the_protection(monkeypatch):
    env = _env([0.0, task.SQUEEZE_LOAD, task.SQUEEZE_LOAD + task.SQUEEZE_STD, task.OVERLOAD_LOAD + 0.02])
    assert torch.allclose(task.grip_load(env), torch.tensor([0.0, 0.125, 0.155, 0.177]), atol=1e-6)
    monkeypatch.setattr(task, "held", lambda env, obj: torch.tensor([1.0, 1.0, 1.0, 0.0]))
    s = task.squeeze(env, None)
    assert s[1] == pytest.approx(1.0) and s[2] == pytest.approx(np.exp(-1.0)) and s[0] < 0.01 and s[3] == 0.0
    assert torch.allclose(task.overload(env), torch.tensor([0.0, 0.0, 0.0, 0.02]), atol=1e-6)
