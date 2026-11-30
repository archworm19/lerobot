"""Pushes on the held object (`sim2real/pushes.HeldPushes`, `mjlab_env.env_cfg(pushes=...)`) on Warp's CPU device.

The fixture's starts hold nothing, so `held` and `both_fingers` are stood in for: the pushes' timing, size, torque,
clearing and stopping are the term's; that the force moves the object is the simulator's (`xfrc_applied`)."""

import pytest

pytest.importorskip("mjlab")
pytest.importorskip("pinocchio")
torch = pytest.importorskip("torch")

from test_start_pool_smoke import _pool  # noqa: E402

from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel  # noqa: E402
from lerobot.felix_jr.harness import api  # noqa: E402
from lerobot.felix_jr.sim2real import mjlab_env as me, mjlab_object as obj, mjlab_task as task  # noqa: E402
from lerobot.felix_jr.sim2real.pushes import GRAVITY, HeldPushes  # noqa: E402

N = 8


def _env(tmp_path, monkeypatch, held=True, touching=True, **pushes):
    holding = torch.full((N,), float(held))
    monkeypatch.setattr(task, "held", lambda env, obj=None: holding)
    monkeypatch.setattr(task, "both_fingers", lambda env: torch.full((N,), float(touching)))
    model = XleRobotModel.load(api.MODEL)
    path = tmp_path / "pool.npz"
    _pool(model).save(path)
    params = {"cooldown_s": (0.1, 0.1), "duration_s": (0.2, 0.2), "episode_share": 1.0, **pushes}
    cfg = me.env_cfg(model, num_envs=N, start_pool=path, randomize=False, pushes=params)
    env = me.make_env(cfg, "cpu")
    env.reset()
    term = env.event_manager.get_term_cfg("held_pushes").func
    assert isinstance(term, HeldPushes)
    return env, term, holding


def _step(env, k=1):
    for _ in range(k):
        env.step(torch.zeros(N, env.action_manager.total_action_dim))


def test_pushes_start_while_held_sized_by_the_weight_and_off_centre(tmp_path, monkeypatch):
    env, term, _ = _env(tmp_path, monkeypatch, weight_scale=(0.5, 0.5))
    _step(env, 5)  # (the cooldown 0.1 s: ~3 steps)
    assert term.started > 0
    on = term.left > 0
    assert on.any()
    xfrc = env.sim.data.xfrc_applied[:, term.body]
    mass = env.sim.model.body_mass
    mass = mass[:, term.body] if mass.ndim == 2 else mass[term.body].expand(N)
    size = torch.linalg.norm(xfrc[on, :3], dim=1)
    assert torch.allclose(size, 0.5 * mass[on].float() * GRAVITY, rtol=1e-4)
    # the torque of a point on the side: perpendicular to the force, not zero
    assert torch.allclose((xfrc[on, :3] * xfrc[on, 3:]).sum(dim=1), torch.zeros(int(on.sum())), atol=1e-6)
    assert (torch.linalg.norm(xfrc[on, 3:], dim=1) > 0).all()
    assert (xfrc[~on] == 0).all()


def test_no_push_unless_held(tmp_path, monkeypatch):
    env, term, _ = _env(tmp_path, monkeypatch, held=False)
    _step(env, 10)
    assert term.started == 0 and (env.sim.data.xfrc_applied == 0).all()


def test_the_force_moves_the_object_and_a_reset_clears_it(tmp_path, monkeypatch):
    env, term, _ = _env(
        tmp_path, monkeypatch, weight_scale=(20.0, 20.0), horizontal=True, duration_s=(1.0, 1.0)
    )
    cyl = obj.of(env)
    start, _ = cyl.pose(env)
    start = start.clone()
    _step(env, 8)
    moved, _ = cyl.pose(env)
    assert (
        torch.linalg.norm((moved - start)[:, :2], dim=1) > 0.005
    ).any()  # (20 weights for ~0.15 s: it slides)
    env.reset()
    assert (term.left == 0).all() and (env.sim.data.xfrc_applied == 0).all()


def test_a_drop_stops_the_push(tmp_path, monkeypatch):
    env, term, _ = _env(tmp_path, monkeypatch, duration_s=(5.0, 5.0))
    _step(env, 5)
    assert (term.left > 0).any()
    monkeypatch.setattr(task, "both_fingers", lambda env: torch.zeros(N))
    _step(env, 1)
    assert (term.left == 0).all() and term.lost > 0 and (env.sim.data.xfrc_applied == 0).all()


def test_the_push_test_gives_one_push_an_episode(tmp_path, monkeypatch):
    # (a push too small to tip the fixture's free-standing objects: a tipped one ends its episode, and the next has its
    # own push)
    env, term, _ = _env(
        tmp_path, monkeypatch, test=True, at_s=0.1, weight_scale=(0.001, 0.001), duration_s=(0.05, 0.05)
    )
    _step(env, 20)
    assert term.started == N and term.pushed.all()
    assert term.survived + term.lost == N  # (each ended: held stood in for, so survived)


def test_the_simple_reward_set(tmp_path):
    model = XleRobotModel.load(api.MODEL)
    path = tmp_path / "pool.npz"
    _pool(model).save(path)
    env = me.make_env(
        me.env_cfg(model, num_envs=2, start_pool=path, randomize=False, rewards="simple"), "cpu"
    )
    assert set(env.reward_manager.active_terms) == {"reach", "held", "action_rate", "failed", "overload"}


def test_the_curriculum_grows_the_pushes_while_they_are_survived(tmp_path, monkeypatch):
    """Every push survived (held throughout): the scale climbs from 1 toward its upper bound; horizontal_share 1: no
    vertical force."""
    env, term, _ = _env(
        tmp_path, monkeypatch, target_survival=0.5, adapt_rate=0.2, duration_s=(0.05, 0.05), horizontal_share=1.0,
        weight_scale=(0.001, 0.001),
    )  # fmt: skip
    _step(env, 40)
    assert term.survived > 0 and term.lost == 0
    assert (
        float(term.scale) > 1.1 and float(term.survival) > 0.5
    )  # (8 worlds: the running survival rises slowly)
    assert (env.sim.data.xfrc_applied[:, term.body, 2] == 0).all()


def test_the_curriculum_shrinks_the_pushes_while_they_are_lost(tmp_path, monkeypatch):
    """Every push lost (a finger off as soon as one starts): the scale falls below 1."""
    env, term, _ = _env(tmp_path, monkeypatch, target_survival=0.75, adapt_rate=0.2, duration_s=(5.0, 5.0))
    for _ in range(30):
        monkeypatch.setattr(task, "both_fingers", lambda env: torch.ones(N))
        _step(env, 1)
        monkeypatch.setattr(task, "both_fingers", lambda env: torch.zeros(N))
        _step(env, 1)
    assert term.lost > 0 and term.survived == 0
    assert float(term.scale) < 1.0
