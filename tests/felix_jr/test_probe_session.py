"""The probe's robot session: its views, its frames, its truth and its scores (`sim2real/probe_session.py`)."""

from dataclasses import dataclass, field

import numpy as np
import pytest
from test_target_sheet import DPI, K, look_at, view

from lerobot.felix_jr.sim2real import probe_session as ps, target_sheet as ts

PYRI = ps.Item("pyri", 0.045, 0.13)


def frame(root_from_pinch=None):
    """A grasp's pinch frame: the approach along the root +x, the jaws across y, at the object's height."""
    f = np.eye(4)
    f[:3, :3] = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]).T  # columns: pinch x -> root y, y -> z, z -> x
    f[:3, 3] = [0.30, -0.10, 0.80]
    return f if root_from_pinch is None else root_from_pinch


def test_the_views_move_as_they_say():
    grasp = frame()
    attack = grasp.copy()
    attack[0, 3] -= 0.05
    center = grasp[:3, 3] + [0.0, 0.0, 0.0]
    views = [ps.View(0.08), ps.View(0.05, across=0.01, up=-0.01), ps.View(0.05, yaw_deg=90.0)]
    a, b, c = ps.view_targets(grasp, attack, center, views)
    assert np.allclose(a[:3, 3], grasp[:3, 3] - [0.08, 0, 0]) and np.allclose(a[:3, :3], grasp[:3, :3])
    assert np.allclose(b[:3, 3], grasp[:3, 3] + [-0.05, 0.01, -0.01])
    # a quarter turn about the vertical through the object: from -x of it to -y of it, still looking at it
    assert np.allclose(c[:3, 3], center + [0.0, -0.05, 0.0])
    assert np.allclose(c[:3, 2], [0.0, 1.0, 0.0])  # (the gripper's axis, the pinch z, toward the object)


def test_the_views_are_far_to_near_and_unique():
    backs = [v.back for v in ps.VIEWS]
    assert backs == sorted(backs, reverse=True) and len(set(ps.VIEWS)) == len(ps.VIEWS)
    assert min(backs) >= 0.03  # (the jaws never at the object: the attack point is 5 cm back)


def test_the_view_taker_takes_a_frame_at_each_view_and_asks_at_each_pose():
    taken, asked = [], []
    taker = ps.ViewTaker(
        lambda: f"frame{len(taken)}" if not taken.append(1) else None,
        ["v01", "v02"],
        ask=lambda q: asked.append(q) or "",
        sleep=lambda s: None,
    )
    moves = [
        "start: gripper open (tips 6 cm apart)",
        "stage [1, 2, 3] cm",
        "step 2",
        "v01 [1, 2, 3] cm",
        "step 4",
        "v02 [1, 2, 3] cm",
        "retreat [1, 2, 3] cm",
    ]
    assert all(taker(m) for m in moves)
    assert [name for name, _ in taker.frames] == [
        "v01",
        "v02",
    ]  # (at v01: before step 4; at v02: before the retreat)
    assert [q.split("?")[0].strip() for q in asked] == ["to stage", "to v01", "to v02", "to retreat"]


def test_the_view_taker_stops_on_no():
    taker = ps.ViewTaker(lambda: None, ["v01"], ask=lambda q: "n", sleep=lambda s: None)
    assert taker("step 1") and not taker("v01 [1, 2, 3] cm")


@dataclass
class Camera:
    def matrix(self):
        return K

    coeffs = ()
    model = "pinhole"
    width = 640


@dataclass
class FakeView:
    """A `WristView`'s fields the session reads: the frame, the lens, where the model puts the camera and jaws."""

    color: np.ndarray
    root_from_camera: np.ndarray
    root_from_pinch: np.ndarray
    camera: Camera = field(default_factory=Camera)
    timestamp: float = 0.0

    @property
    def pinch_from_camera(self):
        return np.linalg.inv(self.root_from_pinch) @ self.root_from_camera


def sheet_frame(root_from_sheet, eye_sheet, page):
    """A frame of the sheet from `eye_sheet` (sheet frame), with the camera and a pinch frame 4 cm below it."""
    cam_from_sheet = look_at(np.array(eye_sheet), (0.0, 0.0, 0.05))
    root_from_camera = root_from_sheet @ np.linalg.inv(cam_from_sheet)
    camera_from_pinch = np.eye(4)
    camera_from_pinch[1, 3] = 0.04
    return FakeView(view(page, cam_from_sheet), root_from_camera, root_from_camera @ camera_from_pinch)


@pytest.fixture(scope="module")
def page():
    return ts.render(45.0, dpi=DPI)


ROOT_FROM_SHEET = np.eye(4)
ROOT_FROM_SHEET[:3, 3] = [0.25, -0.12, 0.76]


def test_a_frame_s_truth_is_the_object_on_the_footprint(page):
    v = sheet_frame(ROOT_FROM_SHEET, (-0.18, 0.03, 0.09), page)
    t = ps.frame_truth(v, PYRI, 1.0)
    center_root = ROOT_FROM_SHEET[:3, 3] + [0.0, 0.0, PYRI.height / 2]
    assert np.linalg.norm(t.center_root - center_root) < 1e-3
    pinch_from_root = np.linalg.inv(v.root_from_pinch)
    assert (
        np.linalg.norm(t.center_pinch - (pinch_from_root[:3, :3] @ center_root + pinch_from_root[:3, 3]))
        < 1e-3
    )
    assert np.degrees(np.arccos(abs(t.axis_pinch @ (pinch_from_root[:3, :3] @ [0, 0, 1])))) < 0.5


def test_no_truth_without_the_sheet():
    blank = FakeView(np.full((480, 640, 3), 128, np.uint8), np.eye(4), np.eye(4))
    assert ps.frame_truth(blank, PYRI, 1.0) is None


def placement_with(views, head_center=None):
    head = None
    if head_center is not None:
        head = (np.asarray(head_center) - [0.0, 0.0, 0.14 / 2], np.array([0.0, 0.0, 1.0]), 0.025, 0.14)
    p = ps.Placement(1, (0.25, -0.12), PYRI, 1.0, head_fit=head)
    p.labels = [ps.view_label(k) for k in range(len(views))]
    p.views = views
    return p


def test_the_scores_from_frames_of_one_spot(page):
    views = [
        sheet_frame(ROOT_FROM_SHEET, eye, page)
        for eye in [(-0.18, 0.03, 0.09), (-0.15, -0.04, 0.07), (-0.2, 0.0, 0.12)]
    ]
    center = ROOT_FROM_SHEET[:3, 3] + [0.0, 0.0, PYRI.height / 2]
    records = [placement_with(views, head_center=center + [0.01, 0.0, 0.0])]
    frames, missed = ps.frames_of(records)
    assert len(frames) == 3 and missed == 0
    assert "3 of 3 frames see the sheet" in ps.quick_check(records[0])

    # the head's fit as the estimate: 10 mm off in the root's x, the radius 2.5 mm over, the height 10 mm over
    est = ps.prior_estimate(ps.head_fit_priors(frames, records))
    err = ps.errors(frames, records, est)
    assert np.allclose(err["center"], 10.0, atol=1.0)
    assert np.allclose(err["radius"], 2.5, atol=0.01) and np.allclose(err["height"], 10.0, atol=0.01)
    assert np.allclose(err["axis_deg"], 0.0, atol=0.5)
    across = ps.across_frames(frames, est)
    assert across["spots"] == 1 and abs(across["mean_error_mm"] - 10.0) < 1.0 and across["spread_mm"] < 1.0
    arm = ps.arm_check(frames, records)
    assert arm["truth_spread_mm"]["max"] < 1.0
    assert abs(arm["head_fit_minus_truth"][0]["xyz_mm"][0] - 10.0) < 1.0


def test_synthetic_priors_miss_by_the_head_s_errors_one_draw_a_spot(page):
    views = [sheet_frame(ROOT_FROM_SHEET, eye, page) for eye in [(-0.18, 0.03, 0.09), (-0.15, -0.04, 0.07)]]
    records = [placement_with(views)]
    frames, _ = ps.frames_of(records)
    sets = ps.synthetic_priors(frames, records, 20, np.random.default_rng(0))
    assert len(sets) == 20 and sets[0].shape == (2, 8)
    misses = []
    for p in sets:
        err = ps.errors(frames, records, ps.prior_estimate(p))
        assert abs(err["center"][0] - err["center"][1]) < 0.01  # (one error for the spot's frames)
        assert np.allclose(err["axis_deg"], 0.0, atol=0.5)  # (the head's fits upright)
        misses.append(err["center"][0])
    assert 5 < np.median(misses) < 40  # (HeadErrors: 1.5 cm across each way, 0.75 up, some weak)


def test_an_object_off_its_target_or_a_target_unseen_is_named():
    on = np.eye(4)
    on[:3, 3] = [-0.40, 0.03, 0.755]
    assert (
        ps.misplaced(np.array([-0.39, 0.04, 0.755]), on, "the board") is None
    )  # (the head's fit: 1-3 cm off)
    off = on.copy()
    off[1, 3] = -0.055  # (probe1_cyl50's spot 2: the object on the board's edge)
    assert "9 cm from the board" in ps.misplaced(np.array([-0.395, 0.034, 0.81]), off, "the board")
    assert "does not see" in ps.misplaced(np.array([-0.39, 0.04, 0.755]), None, "the board")


def test_a_cylinder_is_drawn_where_it_projects():
    image = np.zeros((480, 640, 3), np.uint8)
    cylinder = np.array(
        [0.0, 0.0, 0.2, 0.0, 1.0, 0.0, 0.02, 0.1]
    )  # 20 cm ahead, its axis along the image's y
    ps.draw_cylinder(image, cylinder, K, np.eye(4), (0, 255, 0))
    assert image[240, 320, 1] == 255  # (its center's dot)
    rim = 0.05 * K[1, 1] / 0.2  # (the rims 5 cm up and down the axis)
    assert (
        image[int(240 + rim) - 3 : int(240 + rim) + 4, 320 - 40 : 320 + 40, 1].max() == 255
    )  # (edge on: a line)
    behind = np.zeros_like(image)
    ps.draw_cylinder(behind, cylinder * [1, 1, -1, 1, 1, 1, 1, 1], K, np.eye(4), (0, 255, 0))
    assert behind.max() == 0  # (nothing for a cylinder behind the camera)


def test_prior_use_tells_reading_the_image_from_passing_the_prior_and_overshooting():
    rng = np.random.default_rng(0)
    truth = np.tile([0.0, -0.04, 0.10, 0.0, 1.0, 0.0, 0.025, 0.115], (20, 1))
    priors = [
        truth
        + np.concatenate([rng.normal(0, 0.015, (20, 3)), np.zeros((20, 3)), rng.normal(0, 0.005, (20, 2))], 1)
        for _ in range(6)
    ]
    exact = ps.prior_use(truth, priors, [truth.copy() for _ in priors])
    assert exact["center_z"]["slope"] == pytest.approx(1.0) and exact["center_z"]["right_way"] == 1.0
    assert exact["center_x"]["spread_ratio"] < 1e-9 and exact["center_closer"] == 1.0
    passed = ps.prior_use(truth, priors, [p.copy() for p in priors])
    assert passed["center_z"]["slope"] == pytest.approx(0.0) and passed["center_z"][
        "spread_ratio"
    ] == pytest.approx(1.0)
    over = ps.prior_use(
        truth, priors, [p + 2 * (truth - p) for p in priors]
    )  # (twice the way: past the truth)
    assert over["center_z"]["slope"] == pytest.approx(2.0) and over["center_z"]["right_way"] == 1.0
    assert over["center_z"]["smaller"] < 0.05  # (the right way, and as far off on the other side: ties aside)
