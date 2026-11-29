"""The vision probe on the robot, against ground truth: wrist frames of an object standing on the target sheet.

`docs/sim2real_grasp.md`, "The probe on the robot". Two halves: the session records on the robot (no model runs
there), and `--evaluate` scores any heads on its frames afterwards, on the Mac: a fixed real test set.

  uv run --extra felix_jr --extra felix_jr_sim --extra pyzmq-dep python -m lerobot.felix_jr.sim2real.probe_session \
      <name> --object pyri 45 130 [--spots 6 | --spot X Y ...] [--target sheet|charuco] [--sheet-scale 1.0] [--note "..."]
      [--live <heads.pt> [--live-head iter3_separate]]

  uv run --extra felix_jr_sim python -m lerobot.felix_jr.sim2real.probe_session --evaluate <name> [<name> ...] \
      --heads <heads.pt> [--heads ...] --out <dir> [--priors 12]

**The session** (the right arm; every move through one harness, `api.SAFE`). The table's height first. Then per
spot (`placement.placement_spots`: where the arm reaches the object from the side):

1. **The sheet and the object on it** (`place_object`: the head turns to the spot and shows the object's outline;
   lay the sheet, its ticks around the outline, and stand the object on the ticks; Enter). The head fits the object
   (`fit_cylinder`: the prior, as in a pick), and finds the sheet in the same capture (the head's own truth: its
   calibration against the wrist's).
2. **The views planned** (`VIEWS`: around the best side grasp's attack point, `grasp_candidates`; the attack pool's
   kind of misses: 3-8 cm back, a centimeter across and up, turned 12-15 deg about the object), each solved
   and checked as an attack point is (`grasping.view_poses`: reach, joint margins, the wrist camera clear of the
   table, the arm and its fingertips 1.5 cm clear of the fitted object all along); the whole path in the simulator
   (`check_collisions`: the arm into itself or the table).
3. **Run** (`execute`, the jaws open as on an approach; approved whole, then each pose asked before the arm goes
   there, the steps between them not): at each pose a wrist frame with its joints (`ViewTaker`). Then home.
4. **Checked at once:** how many frames see the sheet (two markers or more), and how far apart the object's
   position from each frame's sheet and joints lands (the arm's and the mount's error). Then the next spot.

Saved in `harness/scratch/sessions/<name>/` (gitignored): `placements.pkl` (a record a spot: the object, the head's
fit and its sheet, each view's `WristView`), `workspace.pkl` (the harness's state). `--assume-estimate`: the spot as
the head's fit (a rehearsal against the fake robot, whose pictures have no object or sheet).

**The evaluation.** Each frame's truth from the sheet it sees (`target_sheet.detect`, through the frame's own lens):
the object's cylinder in the camera's frame, then the pinch frame through the camera's calibrated mount, the
transform the simulator trained with, so the pinch-frame error is the probe's alone. Frames that do not see the sheet
are counted and left out. Per head:

- **the error** of each parameter (the center along the pinch frame's x, y, z, its distance, the radius, the
  height, the axis's angle), by the object's distance from the jaws; for the prior heads with each frame's real head
  fit as the prior, and with `--priors` synthetic ones a spot (`head_prior.HeadErrors` around the truth, one draw a
  spot for all its frames, as in training);
- **the gain curve** (`head_prior.gain_curve`): the estimate's error against its prior's, the synthetic priors;
- **the prior's use** (`prior_use`, the synthetic priors): per parameter, does the head correct the prior's error
  (the slope, the share the right way, the share left smaller) or pass it (the spread ratio); the depth's (the pinch z)
  printed: where the heads differ on real frames (2026-11-28: they all read the image across the table alike and
  differ in how far past the truth they push the depth);
- **across a spot's frames** (the running mean of the per-frame estimates, in the root frame through each frame's
  joints): its error (the bias averaging cannot remove) and the frames' spread about it.

And without any head: **the head's fit** against the truth (the real prior's error: what `HeadErrors` should be), and
**the arm**: the spread of the truth itself across a spot's frames (each frame's sheet through its joints) and the
head's sheet against the wrists'. Writes `<out>/probe_session.json`, and a sheet a spot (`probe_real.sheet`: the first
head's estimate red, the truth blue).
"""

import argparse
import json
import pickle  # nosec B403: the session's own records, written here
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import target_sheet

SESSIONS = Path(__file__).resolve().parents[1] / "harness" / "scratch" / "sessions"
ARM = "right"
SIDE_GRASPS = {"psi": (0.0, 30.0)}
STAGE_UP_M = (
    0.06  # the first pose and the last: this far above the attack point (`grasping.plan_pick`'s stage)
)
SETTLE_S = 0.5  # after the arm reaches a pose, before its frame (the arm's sway)
DISTANCE_BINS_M = (0.0, 0.06, 0.09, 0.13, np.inf)


@dataclass(frozen=True)
class View:
    """A pose to look from, relative to the grasp: `back` along the approach, `across` the jaws, `up`, `yaw_deg`.

    The yaw turns the pose about the vertical through the object's center (from another side). m and deg.
    """

    back: float
    across: float = 0.0
    up: float = 0.0
    yaw_deg: float = 0.0


# far to near, side to side: 16 poses, most between the attack point (5 cm back: the object 6-9 cm from the jaws) and
# the grasp, where the policy works and the probe was trained (its frames past 12 cm few: probe2_cyl50's 8-12 cm back
# views put the object 13-17 cm off, and the head erred there on the simulator's own render of the view too)
VIEWS: tuple[View, ...] = (
    View(0.08),
    View(0.08, yaw_deg=15.0),
    View(0.065, across=-0.01),
    View(0.065),
    View(0.065, across=0.01),
    View(0.05, yaw_deg=-12.0),
    View(0.05, across=-0.01),
    View(0.05),
    View(0.05, across=0.01),
    View(0.05, yaw_deg=12.0),
    View(0.04, across=0.008),
    View(0.04),
    View(0.04, up=0.01),
    View(0.03, across=-0.006),
    View(0.03),
    View(0.03, across=0.006),
)


def view_targets(
    root_from_grasp: np.ndarray, root_from_attack: np.ndarray, center_root: np.ndarray, views: Sequence[View]
) -> list[np.ndarray]:
    """Each view's pinch frame (root, (4, 4)): the grasp's frame moved as `View` says (the approach: attack -> grasp)."""
    approach = root_from_grasp[:3, 3] - root_from_attack[:3, 3]
    approach /= np.linalg.norm(approach)
    across = root_from_grasp[:3, 0]  # (the pinch x: across the jaws)
    out = []
    for v in views:
        frame = root_from_grasp.copy()
        frame[:3, 3] += -v.back * approach + v.across * across + v.up * np.array([0.0, 0.0, 1.0])
        a = np.radians(v.yaw_deg)
        turn = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        frame[:3, :3] = turn @ frame[:3, :3]
        frame[:3, 3] = center_root + turn @ (frame[:3, 3] - center_root)
        out.append(frame)
    return out


@dataclass(frozen=True)
class Item:
    """The object on the sheet: its label, diameter and height (m)."""

    label: str
    diameter: float
    height: float


@dataclass
class Placement:
    """One spot's record (the module docstring)."""

    spot: int
    xy: tuple[float, float]
    item: Item
    sheet_scale: float
    note: str = ""
    target: str = "sheet"  # what the object stands on (`target_sheet.TARGETS`)
    # the head's fit: bottom center (root), axis, radius, height
    head_fit: tuple[np.ndarray, np.ndarray, float, float] | None = None
    root_from_sheet_head: np.ndarray | None = None  # the sheet from the head's capture (None: not seen)
    labels: list[str] = field(default_factory=list)
    views: list[Any] = field(default_factory=list)  # `WristView`s, in `labels`' order
    refused: dict[str, str] = field(default_factory=dict)  # views not planned, why
    outcome: str = ""
    time: float = 0.0


def view_label(k: int) -> str:
    """The label of `VIEWS[k]`: v01, v02, ..."""
    return f"v{k + 1:02d}"


class ViewTaker:
    """`execute(step=True)`'s confirm for a run of views: a wrist frame at each view, each pose asked before going.

    `confirm(label)` comes before every move (`execute.prepare_execution`'s labels: a pose's "<label> [...] cm", the
    steps between "step N", the jaws' "start: gripper ..."). The move after a view's starts with the arm there: the
    frame is taken then. A pose is asked; the steps and the jaws are not (the whole run was approved first).
    """

    def __init__(
        self,
        take: Callable[[], Any],
        labels: Sequence[str],
        ask: Callable[[str], str] = input,
        settle_s: float = SETTLE_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """`take()` returns a wrist frame; `labels` are the views'."""
        self.take, self.labels, self.ask, self.settle_s, self.sleep = take, set(labels), ask, settle_s, sleep
        self.previous = ""
        self.frames: list[tuple[str, Any]] = []

    def __call__(self, label: str) -> bool:
        """Take the frame if the arm is at a view; ask before a pose."""
        name, self.previous = self.previous.split(" ")[0], label
        if name in self.labels:
            self.sleep(self.settle_s)
            self.frames.append((name, self.take()))
        pose = label.split(" ")[0]
        if pose.startswith("step") or pose.startswith("start"):
            return True
        return not self.ask(f"  to {pose}? [Y/n] ").strip().lower().startswith("n")


# ---- the truth --------------------------------------------------------------------------------------------------


def truth_in_camera(camera_from_sheet: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    """The object's center and axis in a camera's frame, from the sheet's pose there (upright on the footprint)."""
    center = camera_from_sheet[:3, :3] @ np.array([0.0, 0.0, height / 2]) + camera_from_sheet[:3, 3]
    return center, camera_from_sheet[:3, 2].copy()


@dataclass
class Truth:
    """A frame's truth: the object in its pinch frame (center, axis) and in the root frame through its joints."""

    center_pinch: np.ndarray
    axis_pinch: np.ndarray
    center_root: np.ndarray
    markers: int
    rms_px: float


def frame_truth(view: Any, item: Item, scale: float, target: str = "sheet") -> Truth | None:
    """A wrist frame's truth from the target it sees (None if it does not)."""
    cam = view.camera
    seen = target_sheet.detect_target(
        target, np.asarray(view.color), cam.matrix(), np.asarray(cam.coeffs), cam.model == "fisheye", scale
    )
    if seen is None:
        return None
    center_cam, axis_cam = truth_in_camera(seen.camera_from_sheet, item.height)
    pinch_from_camera = view.pinch_from_camera
    root_from_camera = view.root_from_camera
    return Truth(
        pinch_from_camera[:3, :3] @ center_cam + pinch_from_camera[:3, 3],
        pinch_from_camera[:3, :3] @ axis_cam,
        root_from_camera[:3, :3] @ center_cam + root_from_camera[:3, 3],
        seen.markers,
        seen.rms_px,
    )


def spread_mm(points: np.ndarray) -> float:
    """The farthest of `points` (N, 3, m) from their mean, mm."""
    return float(1000 * np.linalg.norm(points - points.mean(axis=0), axis=1).max())


def quick_check(placement: Placement) -> str:
    """What the session prints after a spot: frames that see the sheet, the truth's spread across them, the head's."""
    truths = [
        frame_truth(v, placement.item, placement.sheet_scale, placement.target) for v in placement.views
    ]
    seen = [t for t in truths if t is not None]
    text = f"{len(seen)} of {len(truths)} frames see the sheet"
    if len(seen) >= 2:
        roots = np.array([t.center_root for t in seen])
        text += f"; the object through each frame's joints within {spread_mm(roots):.1f} mm of their mean"
        if placement.head_fit is not None:
            bottom, axis, _, height = placement.head_fit
            head = bottom + axis * height / 2
            text += f"; the head's fit {1000 * np.linalg.norm(head - roots.mean(axis=0)):.0f} mm from it"
    return text


# ---- the live view -------------------------------------------------------------------------------------------------

# BGR: the head camera's fit, the wrist's estimate (this frame), their running mean (the spot so far), the truth
COLORS = {"head": (255, 120, 0), "wrist": (0, 0, 255), "mean": (255, 0, 255), "truth": (0, 200, 0)}
LIVE_SCALE = 3  # the frame as the probe sees it (224 x 168), shown this many times larger
LIVE_HEAD = "iter3_separate"  # the head shown by default (if the file has it): sub-experiment 6's best


def draw_cylinder(
    image: np.ndarray,
    cylinder: np.ndarray,
    k: np.ndarray,
    cam_from_pinch: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    """A cylinder (8: center, axis (pinch), radius, height) on `image` (pinhole `k`): its two rims and its center."""
    import cv2

    center, axis, radius, height = cylinder[:3], cylinder[3:6], float(cylinder[6]), float(cylinder[7])
    a = axis / max(float(np.linalg.norm(axis)), 1e-9)
    u = np.cross(a, [1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([0.0, 1.0, 0.0])
    v = np.cross(a, u)
    t = np.linspace(0.0, 2 * np.pi, 48)

    def pixels(points: np.ndarray) -> np.ndarray | None:
        cam = points @ cam_from_pinch[:3, :3].T + cam_from_pinch[:3, 3]
        if (cam[:, 2] <= 0.01).any():
            return None
        uv = cam @ k.T
        return (uv[:, :2] / uv[:, 2:3]).round().astype(np.int32)

    for end in (-0.5, 0.5):
        rim = pixels(center + end * height * a + radius * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v)))
        if rim is not None:
            cv2.polylines(image, [rim.reshape(-1, 1, 2)], True, color, thickness, cv2.LINE_AA)
    dot = pixels(center[None])
    if dot is not None:
        cv2.circle(image, tuple(int(x) for x in dot[0]), 3 * thickness, color, -1, cv2.LINE_AA)


class LiveView:
    """The session's live window: each wrist frame with the head's fit, the wrist's estimate, their mean, the truth.

    The estimate is one prior head of a `probe_train` heads.pt (`LIVE_HEAD` by default), its prior the head's fit, run
    on the frame prepared as the simulator renders (`probe_real.prepare`); the mean is of the spot's estimates so far,
    in the root frame through each frame's joints (`reset` at each spot). The errors against the truth (the target
    seen in the frame) are written on it. `show=False`: nothing shown, the picture returned (tests).
    """

    def __init__(
        self, heads_path: Path, name: str | None = None, device: str = "cpu", show: bool = True
    ) -> None:
        """Load the heads and DINOv2 (`probe_train.load_heads`, `dinov2_small`)."""
        from .probe_train import PRIOR_KINDS, dinov2_small, load_heads

        heads, specs, scale = load_heads(heads_path, device)
        prior_heads = [n for n, spec in specs.items() if spec.kind in PRIOR_KINDS]
        if name is None:
            name = LIVE_HEAD if LIVE_HEAD in prior_heads else (prior_heads or list(specs))[0]
        if name not in specs:
            raise ValueError(f"no head {name!r} in {heads_path}: {list(specs)}")
        self.name, self.heads, self.specs, self.scale = name, {name: heads[name]}, {name: specs[name]}, scale
        self.dino, self.device, self.show = dinov2_small(device, None), device, show
        self.roots: list[np.ndarray] = []

    def reset(self) -> None:
        """A new spot: the mean starts again."""
        self.roots = []

    def __call__(self, view: Any, record: Placement, label: str = "") -> np.ndarray:
        """Estimate, draw and show one wrist frame of `record`'s spot; returns the picture (BGR)."""
        import cv2

        from .probe_real import RealFrame, estimate, prepare

        rgb, k, cam_from_pinch = prepare(view, self.specs[self.name].size)
        if record.head_fit is None:
            raise ValueError("no head fit for the live view")
        prior = fit_in_pinch(record.head_fit, view.root_from_pinch)
        frame = RealFrame(
            "live",
            label,
            None,
            ARM,
            rgb,
            k,
            cam_from_pinch,
            view.root_from_pinch,
            (prior[:3], prior[3:6], float(prior[6]), float(prior[7])),
        )
        est = estimate(
            [frame], self.heads, self.specs, self.scale, self.dino, self.device, priors=prior[None]
        )
        e = est[self.name]
        wrist = np.concatenate([e["center"][0], e["axis"][0], e["size"][0]])
        root_from_pinch = view.root_from_pinch
        self.roots.append(root_from_pinch[:3, :3] @ wrist[:3] + root_from_pinch[:3, 3])
        pinch_from_root = np.linalg.inv(root_from_pinch)
        mean = wrist.copy()
        mean[:3] = pinch_from_root[:3, :3] @ np.mean(self.roots, axis=0) + pinch_from_root[:3, 3]
        truth = frame_truth(view, record.item, record.sheet_scale, record.target)
        shown = {"head": prior, "wrist": wrist, "mean": mean}
        if truth is not None:
            shown["truth"] = np.concatenate(
                [truth.center_pinch, truth.axis_pinch, [record.item.diameter / 2, record.item.height]]
            )
        k_big = k.copy()
        k_big[:2] *= LIVE_SCALE
        picture = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None, fx=LIVE_SCALE, fy=LIVE_SCALE)
        for what in ("truth", "head", "mean", "wrist"):
            if what in shown:
                draw_cylinder(picture, shown[what], k_big, cam_from_pinch, COLORS[what])
        lines = [f"spot {record.spot} {label}: {self.name}, frame {len(self.roots)}"]
        for what in ("head", "wrist", "mean"):
            text = what + (" (running mean)" if what == "mean" else "")
            if truth is not None:
                d = 1000 * np.linalg.norm(shown[what][:3] - truth.center_pinch)
                text += f": {d:.0f} mm off"
            lines.append(text)
        if truth is None:
            lines.append("truth: the target not seen")
        for i, line in enumerate(lines):
            color = COLORS.get(line.split(" ")[0].split(":")[0], (255, 255, 255))
            cv2.putText(
                picture, line, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA
            )
            cv2.putText(
                picture, line, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA
            )
        if self.show:
            cv2.imshow("probe live (blue head, red wrist, magenta mean, green truth)", picture)
            cv2.waitKey(1)
        return picture


# ---- the session --------------------------------------------------------------------------------------------------


def run_placement(
    h: Any,
    item: Item,
    spot: int,
    xy: tuple[float, float],
    table_z: float,
    sheet_scale: float,
    note: str,
    max_vel: float,
    assume_estimate: bool,
    ask: Callable[[str], str] = input,
    stands_on: str = "sheet",
    live: LiveView | None = None,
) -> Placement | None:
    """One spot (the module docstring); its record, or None if the person stopped at the placing."""
    from lerobot.felix_jr.harness import api, grasping
    from lerobot.felix_jr.harness.objects import Object
    from lerobot.felix_jr.harness.primitives import Cylinder, HorizontalPlane
    from lerobot.felix_jr.harness.wrist import wrist_view

    from .robot_session import fit_marks

    radius = item.diameter / 2
    record = Placement(spot, xy, item, sheet_scale, note, stands_on, time=time.time())
    what = "the board's middle square" if stands_on == "charuco" else "the sheet's ticks"
    if stands_on == "charuco":
        print(
            "  lay the board with its middle square under the outline, then stand the object on that square"
        )
    while True:
        capture = h.call("place_object", xy[0], xy[1], item.diameter, item.height, f"spot {spot}: {what}")
        if capture is None:
            return None
        scene = capture.scene
        k_head = np.array([[scene.fx, 0.0, scene.ppx], [0.0, scene.fy, scene.ppy], [0.0, 0.0, 1.0]])
        seen = target_sheet.detect_target(stands_on, scene.color, k_head, scale=sheet_scale)
        record.root_from_sheet_head = None if seen is None else capture.x_root_camera @ seen.camera_from_sheet
        if assume_estimate:
            target = Object(
                item.label, {"body": Cylinder.upright(np.array([*xy, table_z]), item.height, radius)}
            )
            target = h.ws[h.ws.add(target, "assumed", parents=(h.ws.require_id(capture),))]
        else:
            view = h.call("full_view", capture)
            marks = fit_marks(view, xy, radius, item.height, table_z)
            target = h.call("fit_cylinder", view, marks, "up", item.label, radius)
        cylinder = target.part()
        problem = misplaced(cylinder.bottom_root[0], record.root_from_sheet_head, what)
        if problem is None or assume_estimate:
            break
        print(f"  {problem}")
        if ask("  place it again? [Y/n] ").strip().lower().startswith("n"):
            break
    record.head_fit = (
        np.asarray(cylinder.bottom_root[0]),
        np.asarray(cylinder.axis_root[0]),
        float(cylinder.radius[0]),
        float(cylinder.height[0]),
    )
    print("  planning (grasp_candidates: ~1-2 min) ...", flush=True)
    candidates = h.call("grasp_candidates", target, capture, arms=(ARM,), where=SIDE_GRASPS, n=10)
    if not candidates.candidates:
        record.outcome = f"no grasp: {json.dumps(candidates.rejected_by_reason())}"
        return record
    best = camera_above(h.model, candidates.candidates)
    if best is None:
        record.outcome = "no side grasp with the wrist camera above the jaws"
        return record
    print(f"  views around grasp {best.name} (the wrist camera above the jaws)")
    stage = best.claw.root_from_attack.copy()
    stage[2, 3] += STAGE_UP_M
    labels = [view_label(k) for k in range(len(VIEWS))]
    center = cylinder.bottom_root[0] + cylinder.axis_root[0] * float(cylinder.height[0]) / 2
    targets = view_targets(best.claw.root_from_pinch, best.claw.root_from_attack, center, VIEWS)
    poses, record.refused = grasping.view_poses(
        h.model,
        best,
        capture,
        [stage, *targets, stage],
        ["stage", *labels, "retreat"],
        obstacles=[HorizontalPlane(table_z)],
        keep_clear=[cylinder],
    )
    kept = [label for label in poses.labels if label in labels]
    print(
        f"  {len(kept)} of {len(VIEWS)} views planned"
        + (f"; refused: {record.refused}" if record.refused else "")
    )
    if poses.labels[0] != "stage" or poses.labels[-1] != "retreat":
        record.outcome = "the stage or the retreat refused"
        return record
    execution = h.call("prepare_execution", poses, {"start": "open"})
    verdict = h.call("check_collisions", execution, target, table_z=table_z)
    if verdict.startswith("collides"):
        print(f"  the simulator sees the arm collide: {verdict}")
        if not ask("  run it anyway? [y/N] ").strip().lower().startswith("y"):
            record.outcome = "no-go"
            return record
    if live is not None:
        live.reset()

    def take() -> Any:
        frame = wrist_view(h.model, h.client.wrist_capture(ARM))
        if live is not None:
            try:  # (the live view never stops the session)
                live(frame, record)
            except Exception as e:  # noqa: BLE001
                print(f"  (the live view failed: {type(e).__name__}: {e})")
        return frame

    taker = ViewTaker(take, kept, ask)
    previous = h.confirm
    h.confirm = taker
    try:
        h.call("execute", execution, max_vel, step=True)
        record.outcome = "done"
    except api.RefusedError:
        record.outcome = "not run"
    except RuntimeError as e:
        record.outcome = f"stopped: {str(e)[:200]}"
    finally:
        h.confirm = previous
    record.labels = [name for name, _ in taker.frames]
    record.views = [frame for _, frame in taker.frames]
    print(f"  {record.outcome}; {quick_check(record)}")
    return record


# the object this far (across the table) from the target's middle, as the head sees both: not on it. The head's fit
# is 1-3 cm off as a rule (`object_grasping.md`); probe1_cyl50's spot 2, the object on the board's edge: 9 cm
MISPLACED_M = 0.04
CAMERA_ABOVE_M = 0.02  # the wrist camera this much above the pinch point at the attack point, at least


def misplaced(bottom_root: np.ndarray, root_from_target: np.ndarray | None, what: str) -> str | None:
    """Why the object is not on its target as the head sees them (None: it is, as far as the head can tell)."""
    if root_from_target is None:
        return f"the head does not see the target ({what}) in its picture"
    off = float(np.linalg.norm(np.asarray(bottom_root)[:2] - root_from_target[:2, 3]))
    if off > MISPLACED_M:
        return f"the object is {100 * off:.0f} cm from {what} as the head sees them (more than {100 * MISPLACED_M:.0f})"
    return None


def camera_above(model: Any, candidates: Sequence[Any]) -> Any:
    """The best candidate with the wrist camera above the jaws at its attack point (None: none).

    Upside down (the camera under the jaws) the camera sees the table edge on: no target in view (probe1_cyl50's spot
    1), and the object upside down, as the probe never saw it in training.
    """
    from lerobot.felix_jr.harness.grasping import wrist_camera_position

    for candidate in candidates:
        camera = wrist_camera_position(model, ARM, candidate.attack)
        if camera is not None and camera[2] > candidate.attack.root_from_pinch[2, 3] + CAMERA_ABOVE_M:
            return candidate
    return None


def save(records: Sequence[Placement], path: Path) -> None:
    """The session's records, all of them (rewritten after every spot)."""
    path.write_bytes(pickle.dumps(list(records)))


class _Unpickler(pickle.Unpickler):  # nosec B301: our own sessions' files
    """Reads records pickled by the script run as `__main__` (`python -m`: before 2026-11-28 they named it so)."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "__main__" and name in ("Placement", "Item", "View"):
            return globals()[name]
        return super().find_class(module, name)


def load(name: str, root: Path = SESSIONS) -> list[Placement]:
    """A session's records."""
    with open(root / name / "placements.pkl", "rb") as fh:
        return _Unpickler(fh).load()


def record_session(args: argparse.Namespace) -> None:
    """The session on the robot (the module docstring)."""
    from lerobot.felix_jr.harness import api, placement

    label, d, height = args.object
    item = Item(label, float(d) / 1000, float(height) / 1000)
    folder = SESSIONS / args.name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "placements.pkl"
    records = load(args.name) if path.is_file() else []
    if records and any(r.item != item for r in records):
        raise SystemExit(f"{path} has another object ({records[0].item}): a new session")
    if records and any(r.target != args.target for r in records):
        raise SystemExit(
            f"{path} was recorded on the {records[0].target}, not the {args.target}: a new session name"
        )
    under = (
        "the calibration's ChArUco board (9 x 7, 25 mm), the object centered on its middle square"
        if args.target == "charuco"
        else f"the sheet printed for it, its bar {100 * args.sheet_scale:.1f} mm"
    )
    answer = input(
        f"the object: {item.label}, {1000 * item.diameter:.0f} mm across, {1000 * item.height:.0f} mm tall; "
        f"on {under}. Right? [y/N] "
    )
    if not answer.strip().lower().startswith("y"):
        raise SystemExit(
            "stopped: --object LABEL DIAMETER_MM HEIGHT_MM, --target, --sheet-scale (the bar's length / 100 mm)"
        )
    live = None
    if args.live is not None:
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"the live view: loading {args.live} and DINOv2 on {device} ...", flush=True)
        live = LiveView(args.live, args.live_head, device)
        print(f"  showing {live.name}")
    h = api.Harness(endpoint=args.endpoint)
    state = folder / "workspace.pkl"
    if state.is_file():
        h.restore(pickle.loads(state.read_bytes()))  # nosec B301: this session's own state
    table = h.call("table_height", h.call("capture"))
    # (the head's measure, not the calibration's floor: probe2_cyl50's board, seen by the head and the wrist, stood at
    # the head's 75.6 cm against the calibration's 77.8, and the floor's 2 cm cut the head's fit to the object's top half)
    table_z = table.h
    if h.model.floor_z is not None:
        print(
            f"the table: the head's {100 * table_z:.1f} cm (the calibration's floor {100 * h.model.floor_z:.1f})"
        )
    spots = (
        [(float(x), float(y)) for x, y in args.spot]
        if args.spot
        else placement.placement_spots(h.model, item.diameter / 2, item.height, table_z, ARM, n=args.spots)
    )
    print(f"table at {100 * table_z:.1f} cm; spots: " + "; ".join(f"({x:+.3f}, {y:+.3f})" for x, y in spots))
    done = {r.spot for r in records if r.outcome == "done"}
    try:
        for k, xy in enumerate(spots, start=1):
            if k in done:
                print(
                    f"spot {k} is done in this session already: skipped (a new session name to record it again)"
                )
                continue
            print(f"\n=== spot {k} of {len(spots)} ===")
            record = run_placement(
                h,
                item,
                k,
                xy,
                table_z,
                args.sheet_scale,
                args.note,
                args.max_vel,
                args.assume_estimate,
                stands_on=args.target,
                live=live,
            )
            state.write_bytes(pickle.dumps(h.state()))
            if record is None:
                print("stopped")
                return
            records = [r for r in records if r.spot != k] + [record]
            save(records, path)
    finally:
        state.write_bytes(pickle.dumps(h.state()))
    print(f"\ndone: {path}; score it with --evaluate {args.name}")


# ---- the evaluation -----------------------------------------------------------------------------------------------


@dataclass
class Frame:
    """An evaluated frame: its spot (index into the records), its view, its truth."""

    spot: int
    label: str
    view: Any
    truth: Truth


def frames_of(records: Sequence[Placement]) -> tuple[list[Frame], int]:
    """Every frame that sees the sheet, and how many did not."""
    out, missed = [], 0
    for i, r in enumerate(records):
        for label, view in zip(r.labels, r.views, strict=True):
            t = frame_truth(view, r.item, r.sheet_scale, r.target)
            if t is None:
                missed += 1
            else:
                out.append(Frame(i, label, view, t))
    return out, missed


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The angle between rows of `a` and `b` (N, 3), deg, sign-free (an axis either way)."""
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.abs(np.sum(a * b, axis=1)), 0.0, 1.0)))


def errors(
    frames: Sequence[Frame], records: Sequence[Placement], est: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Per frame (N,): the center's error along the pinch x, y, z and its distance, the size's and the axis's (mm, deg)."""
    truth = np.array([f.truth.center_pinch for f in frames])
    d = 1000 * (np.asarray(est["center"]) - truth)
    size = np.array([[records[f.spot].item.diameter / 2, records[f.spot].item.height] for f in frames])
    ds = 1000 * (np.asarray(est["size"]) - size)
    return {
        "x": d[:, 0],
        "y": d[:, 1],
        "z": d[:, 2],
        "center": np.linalg.norm(d, axis=1),
        "radius": ds[:, 0],
        "height": ds[:, 1],
        "axis_deg": angle_deg(np.asarray(est["axis"]), np.array([f.truth.axis_pinch for f in frames])),
    }


def summary(err: Mapping[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, float]:
    """Medians of the absolute errors (and the radius's and height's signed median), over `mask`."""
    m = np.ones(len(err["center"]), bool) if mask is None else mask
    out = {k: float(np.median(np.abs(v[m]))) for k, v in err.items()}
    out |= {
        "radius_signed": float(np.median(err["radius"][m])),
        "height_signed": float(np.median(err["height"][m])),
    }
    return {"n": int(m.sum()), **{k: round(v, 2) for k, v in out.items()}}


def by_distance(frames: Sequence[Frame], err: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """`summary` in bins of the object's distance from the jaws (`DISTANCE_BINS_M`)."""
    distance = np.array([np.linalg.norm(f.truth.center_pinch) for f in frames])
    out = []
    for lo, hi in zip(DISTANCE_BINS_M[:-1], DISTANCE_BINS_M[1:], strict=True):
        m = (distance >= lo) & (distance < hi)
        if m.any():
            out.append({"distance_cm": [100 * lo, 100 * hi], **summary(err, m)})
    return out


def across_frames(frames: Sequence[Frame], est: Mapping[str, np.ndarray]) -> dict[str, float]:
    """The running mean over each spot's frames (root frame): its error, the frames' spread (medians over spots, mm)."""
    centers = np.asarray(est["center"])
    biases, spreads = [], []
    for spot in sorted({f.spot for f in frames}):
        idx = [i for i, f in enumerate(frames) if f.spot == spot]
        if len(idx) < 3:
            continue
        roots = np.array(
            [
                frames[i].view.root_from_pinch[:3, :3] @ centers[i] + frames[i].view.root_from_pinch[:3, 3]
                for i in idx
            ]
        )
        truth = np.array([frames[i].truth.center_root for i in idx]).mean(axis=0)
        biases.append(1000 * np.linalg.norm(roots.mean(axis=0) - truth))
        spreads.append(spread_mm(roots))
    if not biases:
        return {}
    return {
        "spots": len(biases),
        "mean_error_mm": float(np.median(biases)),
        "spread_mm": float(np.median(spreads)),
    }


def fit_in_pinch(fit: tuple[np.ndarray, np.ndarray, float, float], root_from_pinch: np.ndarray) -> np.ndarray:
    """A head fit (bottom center, axis (root), radius, height) as a prior in a pinch frame (8: center, axis, r, h)."""
    bottom, axis, radius, height = fit
    pinch_from_root = np.linalg.inv(root_from_pinch)
    center = np.asarray(bottom) + np.asarray(axis) * height / 2
    return np.concatenate(
        [
            pinch_from_root[:3, :3] @ center + pinch_from_root[:3, 3],
            pinch_from_root[:3, :3] @ axis,
            [radius, height],
        ]
    )


def head_fit_priors(frames: Sequence[Frame], records: Sequence[Placement]) -> np.ndarray:
    """Each frame's real head fit as a prior (N, 8: center, axis, radius, height; its pinch frame)."""
    out = []
    for f in frames:
        fit = records[f.spot].head_fit
        if fit is None:  # (every spot with frames was fitted first: `run_placement`)
            raise ValueError(f"spot {records[f.spot].spot} has frames but no head fit")
        out.append(fit_in_pinch(fit, f.view.root_from_pinch))
    return np.array(out)


def synthetic_priors(
    frames: Sequence[Frame], records: Sequence[Placement], draws: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """`draws` sets of priors (each (N, 8), pinch frames): `HeadErrors` around the truth, one error a spot a set."""
    from .head_prior import UP, HeadErrors, episode_errors

    spots = sorted({f.spot for f in frames})
    table = episode_errors(draws, len(spots), HeadErrors(), rng)
    mean_size = np.mean([[r.item.diameter / 2, r.item.height] for r in records], axis=0)
    out = []
    for k in range(draws):
        rows = []
        for f in frames:
            j = spots.index(f.spot)
            item = records[f.spot].item
            weak = bool(table.weak[k, j])
            radius = mean_size[0] if weak else item.diameter / 2 + table.d_radius[k, j]
            height = mean_size[1] if weak else item.height + table.d_height[k, j]
            center = f.truth.center_root + table.offset[k, j]
            pinch_from_root = np.linalg.inv(f.view.root_from_pinch)
            rows.append(
                np.concatenate(
                    [
                        pinch_from_root[:3, :3] @ center + pinch_from_root[:3, 3],
                        pinch_from_root[:3, :3] @ UP,
                        [max(radius, 0.004), max(height, 0.02)],
                    ]
                )
            )
        out.append(np.array(rows))
    return out


def truth_cylinders(frames: Sequence[Frame], records: Sequence[Placement]) -> np.ndarray:
    """Each frame's true cylinder (N, 8: centre, axis, radius, height; its pinch frame)."""
    return np.array(
        [
            np.concatenate(
                [
                    f.truth.center_pinch,
                    f.truth.axis_pinch,
                    [records[f.spot].item.diameter / 2, records[f.spot].item.height],
                ]
            )
            for f in frames
        ]
    )


# the parameters `prior_use` reads, by their columns in a cylinder (8: centre, axis, radius, height; pinch frame)
PRIOR_USE_COLUMNS = {"center_x": 0, "center_y": 1, "center_z": 2, "radius": 6, "height": 7}
PRIOR_USE_MIN_M = 0.005  # a correction's direction counted where the prior is this far off on the parameter


def prior_use(
    truth: np.ndarray, priors: Sequence[np.ndarray], estimates: Sequence[np.ndarray]
) -> dict[str, Any]:
    """Does the head read the image or pass its prior through (each frame given several priors about the truth)?

    Per parameter (`PRIOR_USE_COLUMNS`; the pinch frame: x across the jaws, z along the gripper, the depth): `slope`,
    the correction made against the one needed (1: corrected fully, 0: the prior passed, above 1 past the truth, below
    0 the wrong way; least squares through zero); `right_way`, the share of corrections toward the truth (where the
    prior is `PRIOR_USE_MIN_M` off or more); `smaller`, the share leaving a smaller error than the prior's (a right-way
    correction can overshoot); `spread_ratio` (the centre's), how much a frame's estimates move as its priors do (0:
    the image decides, 1: the prior passes). And `center_closer`: the share where the 3D centre ends closer.
    """
    p = np.stack(list(priors))  # (K, N, 8)
    e = np.stack(list(estimates))
    t = np.broadcast_to(truth[None], p.shape)
    need, made = t - p, e - p
    out: dict[str, Any] = {}
    for name, c in PRIOR_USE_COLUMNS.items():
        n, m = need[..., c].ravel(), made[..., c].ravel()
        big = np.abs(n) >= PRIOR_USE_MIN_M
        row = {
            "slope": float(np.sum(n * m) / max(np.sum(n * n), 1e-12)),
            "right_way": float(np.mean(np.sign(m[big]) == np.sign(n[big]))) if big.any() else float("nan"),
            "smaller": float(np.mean(np.abs(t[..., c] - e[..., c]) < np.abs(n.reshape(t[..., c].shape)))),
        }
        if c < 3:
            row["spread_ratio"] = float(
                e[..., c].std(axis=0).mean() / max(p[..., c].std(axis=0).mean(), 1e-12)
            )
        out[name] = row
    out["center_closer"] = float(
        np.mean(np.linalg.norm(t[..., :3] - e[..., :3], axis=-1) < np.linalg.norm(need[..., :3], axis=-1))
    )
    return out


def prior_estimate(priors: np.ndarray) -> dict[str, np.ndarray]:
    """Priors as if they were a head's estimates (the prior alone: the reference)."""
    return {"center": priors[:, :3], "axis": priors[:, 3:6], "size": priors[:, 6:8]}


def arm_check(frames: Sequence[Frame], records: Sequence[Placement]) -> dict[str, Any]:
    """Without any head: the truth's spread across a spot's frames, the head's sheet and fit against the wrists'."""
    spreads, head_sheet, head_fit = [], [], []
    for spot in sorted({f.spot for f in frames}):
        roots = np.array([f.truth.center_root for f in frames if f.spot == spot])
        r = records[spot]
        mean = roots.mean(axis=0)
        if len(roots) >= 2:
            spreads.append(spread_mm(roots))
        if r.root_from_sheet_head is not None:
            head_center = (
                r.root_from_sheet_head[:3, :3] @ [0.0, 0.0, r.item.height / 2] + r.root_from_sheet_head[:3, 3]
            )
            head_sheet.append((1000 * (head_center - mean)).round(1).tolist())
        if r.head_fit is not None:
            bottom, axis, radius, height = r.head_fit
            off = 1000 * (bottom + axis * height / 2 - mean)
            head_fit.append(
                {
                    "xyz_mm": off.round(1).tolist(),
                    "radius_mm": round(1000 * (radius - r.item.diameter / 2), 1),
                    "height_mm": round(1000 * (height - r.item.height), 1),
                }
            )
    return {
        "truth_spread_mm": {"median": float(np.median(spreads)), "max": float(np.max(spreads))}
        if spreads
        else None,
        "head_sheet_minus_wrists_mm": head_sheet,
        "head_fit_minus_truth": head_fit,
    }


def evaluate(args: argparse.Namespace) -> None:
    """Score the heads on the sessions' frames (the module docstring)."""
    import cv2

    from .head_prior import gain_curve
    from .probe_real import RealFrame, estimate, prepare, sheet
    from .probe_train import PRIOR_KINDS, dinov2_small, load_heads

    records = [r for name in args.names for r in load(name)]
    frames, missed = frames_of(records)
    print(f"{len(frames)} frames see the sheet, {missed} do not")
    if not frames:
        raise SystemExit("no frame to score")
    result: dict[str, Any] = {"frames": len(frames), "missed": missed, "arm": arm_check(frames, records)}
    real_priors = head_fit_priors(frames, records)
    loaded = [(path, *load_heads(path, args.device)) for path in args.heads]
    # (the frames prepared at the largest size a head reads; `estimate` resizes them down for the others)
    size = max((sp.size for _, _, specs, _ in loaded for sp in specs.values()), key=lambda wh: wh[0])
    real = []
    for f, p in zip(frames, real_priors, strict=True):
        rgb, k, cam_from_pinch = prepare(f.view, size)
        real.append(
            RealFrame(
                ",".join(args.names),
                f.label,
                None,
                ARM,
                rgb,
                k,
                cam_from_pinch,
                f.view.root_from_pinch,
                (p[:3], p[3:6], float(p[6]), float(p[7])),
                str(f.spot),
                float(f.view.timestamp),
            )
        )
    rng = np.random.default_rng(args.seed)
    synthetic = synthetic_priors(frames, records, args.priors, rng)
    prior_err = errors(frames, records, prior_estimate(real_priors))
    result["the head's fit (the prior alone)"] = {
        "all": summary(prior_err),
        "by_distance": by_distance(frames, prior_err),
    }
    dino = dinov2_small(args.device, args.hub)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    first = True
    for path, heads, specs, scale in loaded:
        for name in heads:
            one, spec = {name: heads[name]}, {name: specs[name]}
            est = estimate(real, one, spec, scale, dino, args.device, priors=real_priors)[name]
            err = errors(frames, records, est)
            row: dict[str, Any] = {
                "all": summary(err),
                "by_distance": by_distance(frames, err),
                "across_frames": across_frames(frames, est),
            }
            if specs[name].kind in PRIOR_KINDS:
                gains, alone, outs = [], [], []
                for p in synthetic:
                    raw = estimate(real, one, spec, scale, dino, args.device, priors=p)[name]
                    e = errors(frames, records, raw)
                    gains.append(e["center"])
                    alone.append(errors(frames, records, prior_estimate(p))["center"])
                    outs.append(np.concatenate([raw["center"], raw["axis"], raw["size"]], axis=1))
                row["gain_curve (synthetic priors)"] = gain_curve(
                    np.concatenate(gains), np.concatenate(alone)
                )
                use = prior_use(truth_cylinders(frames, records), synthetic, outs)
                row["prior_use (synthetic priors)"] = use
                z = use["center_z"]
                print(
                    f"  {name}: depth (the pinch z) corrected the right way {100 * z['right_way']:.0f} %, "
                    f"its error smaller {100 * z['smaller']:.0f} % (slope {z['slope']:.2f}); the 3D centre closer "
                    f"{100 * use['center_closer']:.0f} %",
                    flush=True,
                )
            result[f"{path.parent.name}/{name}"] = row
            print(f"{name}: {row['all']}")
            if first:  # (a sheet a spot: the estimate red, the truth blue)
                first = False
                for spot in sorted({f.spot for f in frames}):
                    idx = [i for i, f in enumerate(frames) if f.spot == spot]
                    shown = [real[i] for i in idx]
                    for i, fr in zip(idx, shown, strict=True):
                        t = frames[i].truth
                        fr.head_fit = (
                            t.center_pinch,
                            t.axis_pinch,
                            records[spot].item.diameter / 2,
                            records[spot].item.height,
                        )
                    picture = sheet(
                        shown, {k: v[idx] for k, v in est.items()}, f"spot {spot}: {name} red, truth blue"
                    )
                    cv2.imwrite(str(out_dir / f"spot{spot}.png"), picture)  # (`sheet` draws in BGR)
    (out_dir / "probe_session.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {out_dir / 'probe_session.json'}")


def main(argv: list[str] | None = None) -> None:
    """Command line entry point; see the module docstring."""
    from lerobot.felix_jr.harness import api

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "names",
        nargs="+",
        help="the session (a folder under harness/scratch/sessions/); several with --evaluate",
    )
    parser.add_argument("--object", nargs=3, metavar=("LABEL", "DIAMETER_MM", "HEIGHT_MM"))
    parser.add_argument("--spots", type=int, default=6, help="how many spots placement_spots picks")
    parser.add_argument(
        "--spot",
        nargs=2,
        type=float,
        action="append",
        metavar=("X", "Y"),
        help="a spot of your own (root frame, m: -x away from the robot, +y to its right), in place of --spots; again: more",
    )
    parser.add_argument("--sheet-scale", type=float, default=1.0, help="the printed bar's length / 100 mm")
    parser.add_argument(
        "--target",
        choices=("sheet", "charuco"),
        default="sheet",
        help="what the object stands on: the target sheet, or the calibration's ChArUco board (on its middle square)",
    )
    parser.add_argument(
        "--note", default="", help="what is different about these spots (a distractor, the light)"
    )
    parser.add_argument("--endpoint", default=api.ENDPOINT)
    parser.add_argument("--max-vel", type=float, default=20.0)
    parser.add_argument(
        "--assume-estimate", action="store_true", help="the spot as the head's fit (a rehearsal)"
    )
    parser.add_argument(
        "--live",
        type=Path,
        default=None,
        help="a heads.pt: show each wrist frame with the estimates (LiveView)",
    )
    parser.add_argument("--live-head", default=None, help=f"the head --live shows (default {LIVE_HEAD})")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--heads", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--priors", type=int, default=12, help="synthetic priors a spot, for the gain curve")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hub", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.evaluate:
        if not args.heads or args.out is None:
            parser.error("--evaluate needs --heads and --out")
        import torch

        if args.device == "cpu" and torch.backends.mps.is_available():
            args.device = "mps"
        evaluate(args)
        return
    if args.object is None or len(args.names) != 1:
        parser.error("a session needs one name and --object LABEL DIAMETER_MM HEIGHT_MM")
    args.name = args.names[0]
    record_session(args)


if __name__ == "__main__":  # (the module's own classes, not `__main__`'s, in what it pickles)
    from lerobot.felix_jr.sim2real import probe_session

    probe_session.main()
