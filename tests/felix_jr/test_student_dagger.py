"""DAgger's pieces (`sim2real/student_dagger.py`): the teacher's share over iterations, the columns written, the
teacher's spread from its checkpoint, the fit on the aggregate."""

import pytest

torch = pytest.importorskip("torch")

from lerobot.felix_jr.sim2real.student_dagger import (  # noqa: E402
    MIN_STD,
    beta_at,
    fit,
    replace_columns,
    teacher_std,
)
from lerobot.felix_jr.sim2real.student_train import Actor  # noqa: E402


def test_the_teacher_s_share_falls_linearly_to_zero():
    assert [beta_at(i, 0.5, 4) for i in range(6)] == [0.5, 0.375, 0.25, 0.125, 0.0, 0.0]
    assert beta_at(0, 0.5, 0) == 0.0  # (no schedule: the student drives from the start)


def test_only_the_named_terms_columns_are_written_and_the_observation_is_not_changed():
    actor = torch.zeros(2, 6)
    cols = {"object_in_root": slice(1, 3), "joints": slice(3, 6)}
    out = replace_columns(actor, {"object_in_root": torch.ones(2, 2), "object_size": torch.ones(2, 2)}, cols)
    assert out[:, 1:3].eq(1).all() and out[:, [0, 3, 4, 5]].eq(0).all()
    assert actor.eq(0).all()
    assert torch.equal(replace_columns(actor, None, cols), actor)


def test_the_teacher_s_spread_comes_from_its_checkpoint_floored(tmp_path):
    path = tmp_path / "model.pt"
    torch.save({"actor_state_dict": {"distribution.std_param": torch.tensor([1.5, 0.01])}}, path)
    assert teacher_std(path) == [1.5, MIN_STD]
    torch.save({"actor_state_dict": {"distribution.log_std_param": torch.zeros(2)}}, path)
    assert teacher_std(path) == [1.0, 1.0]


def test_the_fit_brings_the_student_to_the_labels():
    torch.manual_seed(0)
    student, target = Actor(4, 2, (16,)), Actor(4, 2, (16,))
    x = torch.randn(512, 4)
    with torch.no_grad():
        y = target(x)
    w = torch.ones(2)
    optim = torch.optim.AdamW(student.mlp.parameters(), lr=1e-2)
    first = fit(student, optim, x, y, w, 1, 64)
    last = fit(student, optim, x, y, w, 20, 64)
    assert last < 0.2 * first
