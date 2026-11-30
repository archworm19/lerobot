"""The grasp report's arithmetic (`sim2real/grasp_report.py`): the depth read from the pinch frame through a line fitted
on the in-jaws starts, and the breakdowns by it, by the object and by push size."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from lerobot.felix_jr.sim2real.grasp_report import axis_offset, report  # noqa: E402


def _pose(depth_mm, along_m=0.03):
    """An upright axis (x) at `depth_mm` along the fingers (pinch z = -depth), the centre `along_m` up it."""
    p = np.zeros((len(depth_mm), 6))
    p[:, 3] = 1.0  # (the axis along the pinch frame's x)
    p[:, 0] = along_m  # (the centre along the axis: no part of the offset to the axis)
    p[:, 2] = -np.asarray(depth_mm) / 1000
    return p


def test_the_offset_to_the_axis_ignores_where_along_it_the_centre_is():
    np.testing.assert_allclose(axis_offset(_pose([5.0], 0.0)), axis_offset(_pose([5.0], 0.07)))
    np.testing.assert_allclose(axis_offset(_pose([5.0]))[:, 2], [-5.0])


def test_the_report():
    planned = np.array([5.0, 25.0, 5.0, 25.0, 5.0, 25.0, 15.0, 15.0])
    kinds = ["in_jaws"] * 2 + ["attack"] * 4 + ["at_object"] * 2
    diameter = np.array([30, 30, 30, 30, 55, 55, 30, 30]) / 2000
    pool = SimpleNamespace(anchor=np.arange(8), pool=np.array(kinds))
    anchors = [
        {
            "anchor": {"depth": d / 1000, "params": {"psi": 30.0}},
            "placement": {"radius": r, "height": 0.1, "mass_kg": 0.06},
        }
        for d, r in zip(planned, diameter, strict=True)
    ]
    grasped = np.array(
        [5.0, 25.0, 3.0, 20.0, 3.0, 20.0, 18.0, 18.0]
    )  # (attack: shallower; at the object: deeper)
    held = np.array([1, 1, 0, 1, 0, 1, 1, 1], bool)
    ep = {"rows": np.arange(8), "at_reset": _pose(planned), "first": _pose(grasped), "held_end": held}
    pushed = dict(ep, held_end=np.array([1, 1, 0, 0, 0, 1, 1, 0], bool))
    r = report({0.0: ep, 1.0: pushed}, pool, anchors, 50.0)
    f = r["depth_fit"]
    assert f["slope"] == pytest.approx(-1.0) and f["intercept_mm"] == pytest.approx(0.0, abs=1e-6)
    a = r["all"]["attack_depth"]
    assert a["n"] == 4 and a["shift_median_mm"] == pytest.approx(-3.5)
    assert a["held_by_grasped_depth"]["0-8"] == {"n": 2, "held": 0.0}
    assert a["held_by_grasped_depth"]["16-24"] == {"n": 2, "held": 1.0}
    assert r["all"]["held"]["held"] == pytest.approx(6 / 8)
    small = r["up_to_50_mm"]
    assert small["held"]["n"] == 6 and small["attack_depth"]["n"] == 2  # (the 55 mm ones left out)
    assert r["all"]["pushes"]["1"]["held"]["held"] == pytest.approx(4 / 8)
    assert r["all"]["by_height"]["80-120"]["n"] == 8 and r["all"]["by_mass"]["50-80"]["n"] == 8
