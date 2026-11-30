"""An image student on the robot: it drives the arm from the attack point, every step recorded.

`docs/student_distillation.md` (the robot). The harness does what it does for a pick up to the attack point: the
object placed (`place_object`; on the target sheet with `--target sheet`, the truth for later), the head's fit
(`fit_cylinder`: the student's prior, as in the simulator: the head camera's), a side grasp with the wrist camera above
the jaws planned (`grasp_candidates`, `plan_pick`), its stage and attack point run (`execute`, the jaws open, the arm
held there). Then the student, through the server's `policy_step` (one request a step: the goals written, the joints
read, the wrist's newest frame), each step as in the simulator it was trained in:

- **the observation** (`Observer`): the actor's 28 own columns (`image_student.proprio_columns`): the joints relative
  to the simulator's rest pose in its order and units (rad; the gripper through the calibrated opening map; the
  simulated fingers' give, which the robot has no sensor for, 0), their velocities (from the readings' differences),
  the servos' loads (`--loads gripper`, the default: the gripper's mapped to the simulator's scale through the grip
  trials' fit, `mjlab_task`'s squeeze constants; the arm's 0, near the simulator's, not calibrated; `all`: the arm's as
  read, a test), the last action;
- **the prior** (`Prior`): the head's fit in this step's pinch frame through the joints; carried with the jaws once
  the gripper stalls on the object (its reading a few units short of its goal, the load up: the simulator's `held`
  the robot cannot read);
- **the frame** (`FramePrep`): the wrist's newest, undistorted through its calibrated lens, resized to the student's;
- **the action** (`Targets`): the delta joint targets the simulator's action term makes (`mjlab_task`: 1 deg a step an
  arm joint, 2 units the gripper, kept within the caps of the reading and the joints' ranges); the server's caps
  again on its side.

`--mode drive`: the student's targets are sent. `--mode shadow`: the student runs and is recorded, its targets not
sent; the arm follows the plan instead (attack -> grasp in joint space, the jaws closed until they stall, the lift):
its inputs, rate and predictions checked with no risk, and the same recording. Stopped by: the steps (`--steps`), the
pinch point below the table plus a margin, an overload, Ctrl+C (the arm holds where it is). Then asked: held or not;
the jaws opened and home.

Saved in `harness/scratch/sessions/<name>/trial_<n>/`: `steps.npz` (per step: the time, the frame's and the reading's
times, the joints read, the loads read, the goals sent, the action, the observation, the prior, the student's
auxiliary cylinder, the step's timings), `frames/` (the raw wrist frames, JPEG) and `inputs.npy` (the prepared frames
the student saw), `trial.json` (the object, the spot, the head's fit, the sheet's truth, the plan, the student, the
mode, the outcome).

  uv run --extra felix_jr --extra felix_jr_sim --extra pyzmq-dep python -m lerobot.felix_jr.sim2real.robot_student \
      <name> --object pyri 45 130 --student <image student.pt> [--mode shadow|drive] [--spots 3 | --spot X Y ...]
      [--target sheet|none] [--steps 360] [--rate 29.4] [--loads gripper|all] [--device cpu|mps]
"""

import argparse
import json
import math
import pickle  # nosec B403: the session's own harness state
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.felix_jr.calibration.joint_sim import REST

from .mjlab_task import ARM_CAP_DEG, ARM_STEP_DEG, GRIPPER_CAP_UNITS, GRIPPER_STEP_UNITS

SESSIONS = Path(__file__).resolve().parents[1] / "harness" / "scratch" / "sessions"
ARM = "right"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
KEYS = tuple(f"{j}.pos" for j in (*ARM_JOINTS, "gripper"))  # (the robot's, in the simulator's actuator order)
FINGER_GIVES = 2  # (the simulator's joints 7 and 8: the fingers' give, no sensor on the robot)
SIM_START_GRIPPER = (
    30.0  # (the simulator's rest pose's gripper, `mjlab_env.env_cfg`'s start: its joints' defaults)
)
# the grip trials' fit (`mjlab_task.SQUEEZE_LOAD`'s note): the robot's load = 0.92 x the simulator's + 4.5 points
LOAD_SLOPE, LOAD_OFFSET_PCT = 0.92, 4.5
# the jaws stalled on the object: the gripper's reading this many units short of its goal, its load past this (%)
STALL_UNITS, STALL_LOAD_PCT = 3.0, 8.0
TABLE_MARGIN_M = 0.01  # the pinch point this far above the table at least, or the student is stopped


def sim_angles(model: Any, arm: str, pos: Mapping[str, float]) -> np.ndarray:
    """The simulator's joint angles (rad, its 6 actuated joints in order) of the robot's readings."""
    from .mjlab_env import joint_targets

    a = joint_targets(model, arm, pos)
    return np.array([a[j] for j in (*ARM_JOINTS, "gripper")])


@dataclass
class Observer:
    """The student's own 28 columns, as the simulator's actor observation has them (the module docstring)."""

    model: Any
    arm: str = ARM
    loads: str = "gripper"
    default: np.ndarray = field(init=False)
    last_angles: np.ndarray | None = None
    last_time: float | None = None
    last_action: np.ndarray = field(default_factory=lambda: np.zeros(6))

    def __post_init__(self) -> None:
        """The simulator's rest pose (its joints' defaults), in its angles."""
        self.default = sim_angles(self.model, self.arm, {**REST, "gripper.pos": SIM_START_GRIPPER})

    def reset(self) -> None:
        """A new episode: no velocity yet, no last action."""
        self.last_angles, self.last_time, self.last_action = None, None, np.zeros(6)

    def __call__(self, pos: Mapping[str, float], load_pct: Mapping[str, float], at: float) -> np.ndarray:
        """The 28 columns (joint_pos 8, joint_vel 8, servo_loads 6, actions 6) for a reading taken `at` (s)."""
        angles = sim_angles(self.model, self.arm, pos)
        vel = np.zeros(6)
        if self.last_angles is not None and self.last_time is not None and at > self.last_time:
            vel = (angles - self.last_angles) / (at - self.last_time)
        self.last_angles, self.last_time = angles, at
        joint_pos = np.concatenate([angles - self.default, np.zeros(FINGER_GIVES)])
        joint_vel = np.concatenate([vel, np.zeros(FINGER_GIVES)])
        return np.concatenate([joint_pos, joint_vel, self.sim_loads(load_pct), self.last_action]).astype(
            np.float32
        )

    def sim_loads(self, load_pct: Mapping[str, float]) -> np.ndarray:
        """The servos' loads on the simulator's scale (a fraction of the stall torque, signed as the reading)."""
        out = np.zeros(6)
        if self.loads == "all":
            out[:5] = [load_pct.get(k, 0.0) / 100.0 for k in KEYS[:5]]
        g = float(load_pct.get("gripper.pos", 0.0))
        out[5] = math.copysign(max(0.0, abs(g) - LOAD_OFFSET_PCT) / LOAD_SLOPE / 100.0, g)
        return out


@dataclass
class Targets:
    """The simulator's delta joint targets in the robot's units (`mjlab_task.DeltaJointTargetAction`)."""

    goals: dict[str, float]  # the targets now (deg; the gripper 0-100)

    def step(self, action: np.ndarray, reading: Mapping[str, float]) -> dict[str, float]:
        """The targets after `action` (6, clipped to [-1, 1]), each within its cap of `reading` and its range."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        for i, key in enumerate(KEYS):
            gripper = key == "gripper.pos"
            step, cap = (GRIPPER_STEP_UNITS, GRIPPER_CAP_UNITS) if gripper else (ARM_STEP_DEG, ARM_CAP_DEG)
            t = self.goals[key] + float(a[i]) * step
            t = min(max(t, reading[key] - cap), reading[key] + cap)
            if gripper:
                t = min(max(t, 0.0), 100.0)
            self.goals[key] = t
        return dict(self.goals)


@dataclass
class Prior:
    """The head's fit (root frame) as the student's prior, in each step's pinch frame; carried with the jaws once held."""

    fit: tuple[np.ndarray, np.ndarray, float, float]  # (bottom, axis, radius, height), root frame
    jaws: np.ndarray | None = None  # (8,) the prior in the pinch frame while held

    def __call__(self, root_from_pinch: np.ndarray, held: bool) -> np.ndarray:
        """The prior (8: centre, axis, radius, height; pinch frame) for this step."""
        from .probe_session import fit_in_pinch

        if held:
            if self.jaws is None:
                self.jaws = fit_in_pinch(self.fit, root_from_pinch)
            return self.jaws
        if self.jaws is not None:  # (let go: it stays where the jaws left it, root frame)
            c = root_from_pinch[:3, :3] @ self.jaws[:3] + root_from_pinch[:3, 3]
            axis = root_from_pinch[:3, :3] @ self.jaws[3:6]
            height = float(self.jaws[7])
            self.fit = (c - axis * height / 2, axis, float(self.jaws[6]), height)
            self.jaws = None
        return fit_in_pinch(self.fit, root_from_pinch)


def stalled(goal: float, reading: float, load_pct: float) -> bool:
    """The jaws closed on something: the gripper's reading short of its goal, its load up (the robot's `held`)."""
    return reading - goal > STALL_UNITS and abs(load_pct) > STALL_LOAD_PCT


class FramePrep:
    """The wrist's frames as the simulator renders them: undistorted through the calibrated lens, then resized."""

    def __init__(self, camera: Any, size: tuple[int, int]) -> None:
        """The undistortion's maps (once) for `camera`'s frames (`model.wrist_cameras[arm]`), output `size` (W, H)."""
        import cv2

        k = camera.matrix()
        self.size = tuple(size)
        self.camera_size = (int(camera.width), int(camera.height))
        self.maps = cv2.initUndistortRectifyMap(
            k, np.asarray(camera.coeffs), None, k, (camera.width, camera.height), cv2.CV_16SC2
        )

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """The frame (RGB uint8, the camera's size) undistorted and resized (as `probe_real.prepare`)."""
        import cv2

        if (
            rgb.shape[1],
            rgb.shape[0],
        ) != self.camera_size:  # (a frame not at the calibrated size: scaled to it)
            rgb = cv2.resize(rgb, self.camera_size, interpolation=cv2.INTER_LINEAR)
        und = cv2.remap(rgb, *self.maps, interpolation=cv2.INTER_LINEAR)
        return cv2.resize(und, self.size, interpolation=cv2.INTER_AREA)


class StudentPolicy:
    """The image student and DINOv2-S: the action and the auxiliary cylinder of a prepared frame, columns and prior."""

    def __init__(self, path: Path, device: str = "cpu", hub: Path | None = None, dino: Any = None) -> None:
        """The student (`image_student.load_image_student`) and the frozen DINOv2-S (or `dino`: a test's)."""
        import torch

        from .image_student import load_image_student
        from .probe_train import dinov2_small

        torch.set_num_threads(4)
        self.device = device
        self.student, self.info = load_image_student(path, device)
        self.dino = dino if dino is not None else dinov2_small(device, hub)
        self.size = tuple(self.info["size"])
        self.blocks = tuple(self.info["blocks"])

    def __call__(
        self, frame: np.ndarray, proprio: np.ndarray, prior: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """(the action (6), the auxiliary cylinder (9: centre, axis, radius, height in m; in view, a logit))."""
        import torch

        from .image_student import patches_of
        from .probe_train import decode

        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(frame))[None].to(self.device)
            p = torch.from_numpy(proprio)[None].to(self.device)
            q = torch.from_numpy(np.asarray(prior, dtype=np.float32))[None].to(self.device)
            action, aux = self.student(patches_of(self.dino, x, self.blocks), p, q)
            d = decode(aux, self.student.cylinder_scale)
            cyl = torch.cat([d["center"], d["axis"], d["size"], aux[:, 8:9]], dim=1)
            return action[0].float().cpu().numpy(), cyl[0].float().cpu().numpy()


@dataclass
class Recording:
    """A trial's steps (the module docstring's `steps.npz`), and its frames."""

    rows: dict[str, list[Any]] = field(default_factory=dict)
    raw: list[np.ndarray] = field(default_factory=list)
    inputs: list[np.ndarray] = field(default_factory=list)

    def add(self, raw: np.ndarray | None, prepared: np.ndarray, **values: Any) -> None:
        """One step."""
        for k, v in values.items():
            self.rows.setdefault(k, []).append(np.asarray(v))
        if raw is not None:
            self.raw.append(raw)
        self.inputs.append(prepared)

    def save(self, folder: Path) -> None:
        """Into `folder`: steps.npz, inputs.npy, frames/<step>.jpg."""
        import cv2

        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "steps.npz", **{k: np.stack(v) for k, v in self.rows.items()})
        if self.inputs:
            np.save(folder / "inputs.npy", np.stack(self.inputs))
        frames = folder / "frames"
        frames.mkdir(exist_ok=True)
        for k, rgb in enumerate(self.raw):
            cv2.imwrite(
                str(frames / f"{k:04d}.jpg"),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )


def scripted_goals(
    start: Mapping[str, float], grasp: Mapping[str, float], lift: Mapping[str, float], steps: int
) -> Callable[[int, Mapping[str, float], Mapping[str, float], float], dict[str, float]]:
    """Shadow mode's arm: the plan's grasp, at the student's pace.

    Attack -> grasp in joint space (a third of the steps), the jaws closed 2 units a step until they stall, then the
    lift (another third), then held there. A function of the step, the last goals sent, the reading, the gripper's
    load (%).
    """
    approach_steps = max(steps // 3, 1)
    phase: dict[str, int | None] = {"closed_at": None}

    def goals(
        k: int, last: Mapping[str, float], reading: Mapping[str, float], load_pct: float
    ) -> dict[str, float]:
        if k < approach_steps:
            f = (k + 1) / approach_steps
            out = {key: start[key] + f * (grasp[key] - start[key]) for key in KEYS if key != "gripper.pos"}
            return {
                **out,
                "gripper.pos": float(last["gripper.pos"]),
            }  # (the plan's poses: the arm's joints only)
        if phase["closed_at"] is None:
            g = float(last["gripper.pos"]) - GRIPPER_STEP_UNITS
            if stalled(g, float(reading["gripper.pos"]), load_pct) or g <= 0.0:
                phase["closed_at"] = k
            return {**{key: grasp[key] for key in KEYS if key != "gripper.pos"}, "gripper.pos": max(g, 0.0)}
        closed_at = phase["closed_at"]
        f = min(1.0, (k - closed_at) / approach_steps)
        out = {key: grasp[key] + f * (lift[key] - grasp[key]) for key in KEYS if key != "gripper.pos"}
        return {**out, "gripper.pos": float(last["gripper.pos"])}

    return goals


def run_episode(
    client: Any,
    model: Any,
    policy: Any,
    prep: FramePrep,
    observer: Observer,
    prior: Prior,
    steps: int,
    rate_hz: float,
    table_z: float,
    mode: str = "drive",
    script: Any = None,
    arm: str = ARM,
    should_stop: Callable[[], bool] = lambda: False,
) -> tuple[Recording, str]:
    """One trial from where the arm is (the module docstring); the recording and why it ended."""
    from lerobot.felix_jr.calibration.xle_robot_model import pinch_frame

    observer.reset()
    rec = Recording()
    reply = client.policy_step(arm, {k: float(v) for k, v in client.get_state()[f"{arm}_arm"].items()})
    targets = Targets(dict(reply.sent))
    last_sent = dict(reply.sent)
    period, ended = 1.0 / rate_hz, "steps"
    try:
        for k in range(steps):
            started = time.perf_counter()
            pose = {key: float(reply.pos[key]) for key in KEYS}
            root_from_pinch = model.frame_pose(pinch_frame(arm), model.joint_vector({arm: pose}))
            if root_from_pinch[2, 3] < table_z + TABLE_MARGIN_M:
                ended = f"the pinch point {100 * (root_from_pinch[2, 3] - table_z):.1f} cm above the table"
                break
            if reply.overload:
                ended = "the gripper overloaded"
                break
            if should_stop():
                ended = "stopped"
                break
            load_g = float(reply.load_pct.get("gripper.pos", 0.0))
            held = stalled(targets.goals["gripper.pos"], pose["gripper.pos"], load_g)
            frame = prep(reply.frame)
            proprio = observer(pose, reply.load_pct, reply.read_at)
            prior_now = prior(root_from_pinch, held)
            inferred = time.perf_counter()
            action, cylinder = policy(frame, proprio, prior_now)
            inferred = time.perf_counter() - inferred
            observer.last_action = np.asarray(action, dtype=float)
            student_goals = targets.step(action, pose)
            # (shadow: the plan's arm; the student's targets kept to itself, from its own last ones)
            goals = student_goals if mode == "drive" else script(k, last_sent, pose, load_g)
            sent_at = time.perf_counter()
            rec.add(
                reply.frame, frame, t=time.time(), read_at=reply.read_at, frame_at=reply.frame_at or 0.0,
                pos=np.array([pose[key] for key in KEYS]), load_pct=np.array([reply.load_pct.get(key, 0.0) for key in KEYS]),
                student_goals=np.array([student_goals[key] for key in KEYS]), sent=np.array([goals[key] for key in KEYS]),
                action=action, obs=proprio, prior=prior_now, cylinder=cylinder, held=held,
                infer_ms=1000 * inferred,
            )  # fmt: skip
            reply = client.policy_step(arm, goals)
            last_sent = dict(reply.sent)
            rec.rows.setdefault("step_ms", []).append(np.asarray(1000 * (time.perf_counter() - sent_at)))
            rest = period - (time.perf_counter() - started)
            if rest > 0:
                time.sleep(rest)
            rec.rows.setdefault("loop_ms", []).append(np.asarray(1000 * (time.perf_counter() - started)))
    except KeyboardInterrupt:
        ended = "stopped (Ctrl+C)"
    finally:
        client.policy_end(arm)  # (the servos hold the last goals)
    return rec, ended


def main(argv: Sequence[str] | None = None) -> None:
    """The session on the robot (the module docstring)."""
    from lerobot.felix_jr.harness import api, placement
    from lerobot.felix_jr.harness.objects import Object
    from lerobot.felix_jr.harness.primitives import Cylinder

    from . import target_sheet
    from .probe_session import SIDE_GRASPS, STAGE_UP_M, Item, camera_above, misplaced
    from .robot_session import fit_marks

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    parser.add_argument("--object", nargs=3, required=True, metavar=("LABEL", "DIAMETER_MM", "HEIGHT_MM"))
    parser.add_argument("--student", type=Path, required=True, help="an image student (`image_student`)")
    parser.add_argument("--mode", choices=("shadow", "drive"), default="shadow")
    parser.add_argument("--spots", type=int, default=3)
    parser.add_argument("--spot", type=float, nargs=2, action="append", metavar=("X", "Y"))
    parser.add_argument("--target", choices=("sheet", "none"), default="sheet")
    parser.add_argument("--sheet-scale", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--rate", type=float, default=29.4, help="steps a second (the students': 29.4)")
    parser.add_argument("--loads", choices=("gripper", "all"), default="gripper")
    parser.add_argument(
        "--device", default="cpu", help="the student's (cpu: steadier than mps, `infer_bench`)"
    )
    parser.add_argument("--max-vel", type=float, default=20.0, help="the harness's moves to the attack point")
    parser.add_argument("--endpoint", default=api.ENDPOINT)
    parser.add_argument("--assume-estimate", action="store_true", help="the spot as the fit (no head fit)")
    parser.add_argument(
        "--fake",
        action="store_true",
        help="a rehearsal against the fake robot (`server --fake`): the spot as the fit, and the calibration's check "
        "against the robot's servos skipped (the fake's cannot match; never for the real robot)",
    )
    parser.add_argument("--hub", type=Path, default=None)
    args = parser.parse_args(argv)

    label, d, height = args.object
    item = Item(label, float(d) / 1000, float(height) / 1000)
    folder = SESSIONS / args.name
    folder.mkdir(parents=True, exist_ok=True)
    mode = args.mode
    on = (
        "on the sheet printed for it (`target_sheet`), on its ticks"
        if args.target == "sheet"
        else "on the table"
    )
    answer = input(
        f"the object: {item.label}, {1000 * item.diameter:.0f} mm across, {1000 * item.height:.0f} mm tall (measured), "
        f"{on}. Right? [y/N] "
    )
    if not answer.strip().lower().startswith("y"):
        raise SystemExit("stopped: --object LABEL DIAMETER_MM HEIGHT_MM (measured), --target")
    if mode == "drive":
        answer = input(
            f"the student DRIVES the right arm from each attack point ({args.steps} steps). Ready? [y/N] "
        )
        if not answer.strip().lower().startswith("y"):
            raise SystemExit("stopped: --mode shadow to watch it first")
    print(f"the student: {args.student} on {args.device} ...", flush=True)
    policy = StudentPolicy(args.student, args.device, args.hub)
    if args.fake:
        from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel

        args.assume_estimate = True
        model = XleRobotModel.load(api.MODEL)
        model.check_robot = lambda client: None  # type: ignore[method-assign]  # (the fake robot only)
        h = api.Harness(endpoint=args.endpoint, model=model)
    else:
        h = api.Harness(endpoint=args.endpoint)
    state = folder / "workspace.pkl"
    if state.is_file():
        h.restore(pickle.loads(state.read_bytes()))  # nosec B301: this session's own state
    prep = FramePrep(h.model.wrist_cameras[ARM], policy.size)
    observer = Observer(h.model, ARM, args.loads)
    if args.fake:  # (the fake robot's depth is synthetic: the calibration's table)
        from .scene import TABLE_Z

        table_z = float(h.model.floor_z if h.model.floor_z is not None else TABLE_Z)
    else:
        table_z = h.call("table_height", h.call("capture")).h
    spots = (
        [(float(x), float(y)) for x, y in args.spot]
        if args.spot
        else placement.placement_spots(h.model, item.diameter / 2, item.height, table_z, ARM, n=args.spots)
    )
    print(f"table at {100 * table_z:.1f} cm; spots: " + "; ".join(f"({x:+.3f}, {y:+.3f})" for x, y in spots))
    trial = len(list(folder.glob("trial_*")))
    try:
        for k, xy in enumerate(spots, start=1):
            print(f"\n=== spot {k} of {len(spots)}: ({xy[0]:+.3f}, {xy[1]:+.3f}) ===")
            what = "the sheet's ticks" if args.target == "sheet" else "the outline"
            while True:  # (placed, seen, fitted; again if the head's fit is off the sheet's middle)
                # (the fake robot: nothing to place; `place_object`'s live view waits for a key)
                capture = (
                    h.call("capture")
                    if args.fake
                    else h.call("place_object", xy[0], xy[1], item.diameter, item.height, f"spot {k}: {what}")
                )
                if capture is None:
                    break
                truth = None
                if args.target == "sheet":
                    sc = capture.scene
                    k_head = np.array([[sc.fx, 0.0, sc.ppx], [0.0, sc.fy, sc.ppy], [0.0, 0.0, 1.0]])
                    seen = target_sheet.detect_target("sheet", sc.color, k_head, scale=args.sheet_scale)
                    truth = None if seen is None else capture.x_root_camera @ seen.camera_from_sheet
                if args.assume_estimate:
                    target = Object(
                        item.label,
                        {"body": Cylinder.upright(np.array([*xy, table_z]), item.height, item.diameter / 2)},
                    )
                    target = h.ws[h.ws.add(target, "assumed", parents=(h.ws.require_id(capture),))]
                else:
                    view = h.call("full_view", capture)
                    marks = fit_marks(view, xy, item.diameter / 2, item.height, table_z)
                    target = h.call("fit_cylinder", view, marks, "up", item.label, item.diameter / 2)
                cyl = target.part()
                if args.fake or args.target != "sheet":
                    break
                problem = (
                    "the head does not see the sheet (two markers at least)"
                    if truth is None
                    else misplaced(cyl.bottom_root[0], truth, what)
                )
                if problem is None:
                    break
                print(f"  {problem}")
                if input("  place it again? [Y/n] ").strip().lower().startswith("n"):
                    break
            if capture is None:
                break
            fit = (
                np.asarray(cyl.bottom_root[0]),
                np.asarray(cyl.axis_root[0]),
                float(cyl.radius[0]),
                float(cyl.height[0]),
            )
            print("  planning (grasp_candidates: ~1-2 min) ...", flush=True)
            candidates = h.call("grasp_candidates", target, capture, arms=(ARM,), where=SIDE_GRASPS, n=10)
            best = camera_above(h.model, candidates.candidates) if candidates.candidates else None
            if best is None:
                print("  no side grasp with the wrist camera above the jaws: next spot")
                continue
            pick = h.call("plan_pick", candidates, best.name, stage_up=STAGE_UP_M)
            approach = h.call("select_poses", pick, "stage", "pick.back")
            execution = h.call("prepare_execution", approach, {"start": "open"})
            verdict = h.call("check_collisions", execution, target, table_z=table_z)
            if verdict.startswith("collides"):
                print(f"  the simulator sees the arm collide: {verdict}: next spot")
                continue
            h.call("execute", execution, args.max_vel, hold=True)
            trial += 1
            joints = dict(zip(pick.labels, pick.joints, strict=True))
            script = scripted_goals(joints["pick.back"], joints["pick"], joints["lift"], args.steps)
            print(
                f"  trial {trial}: the student ({mode}), {args.steps} steps at {args.rate} Hz (Ctrl+C stops)"
            )
            rec, ended = run_episode(
                h.client,
                h.model,
                policy,
                prep,
                observer,
                Prior(fit),
                args.steps,
                args.rate,
                table_z,
                mode,
                script,
            )
            loop = np.array([float(v) for v in rec.rows.get("loop_ms", [])])
            infer = np.array([float(v) for v in rec.rows.get("infer_ms", [])])
            print(
                f"  ended: {ended}; {len(loop)} steps, a step {np.median(loop) if len(loop) else float('nan'):.0f} ms "
                f"(p90 {np.percentile(loop, 90) if len(loop) else float('nan'):.0f}), the student "
                f"{np.median(infer) if len(infer) else float('nan'):.0f} ms"
            )
            outcome = (
                input("  held? [y = held / n = not / p = partly / s = skip] ").strip().lower()[:1] or "s"
            )
            out = folder / f"trial_{trial}"
            rec.save(out)
            (out / "trial.json").write_text(json.dumps({
                "object": [item.label, item.diameter, item.height], "spot": list(xy), "head_fit": [v.tolist() if hasattr(v, "tolist") else v for v in fit],
                "sheet_truth": None if truth is None else truth.tolist(), "student": str(args.student), "mode": mode,
                "steps": args.steps, "rate": args.rate, "loads": args.loads, "ended": ended, "held": outcome,
                "plan": {lab: dict(j) for lab, j in joints.items()}, "table_z": table_z, "time": time.time(),
            }, indent=1))  # fmt: skip
            print(f"  saved {out}")
            if input("  open the jaws and go home? [Y/n] ").strip().lower() != "n":
                h.client.grip(f"{ARM}_arm", 60.0, seconds=1.0)
                h.call("home")
            state.write_bytes(pickle.dumps(h.state()))
    finally:
        state.write_bytes(pickle.dumps(h.state()))
    print(f"\ndone: {folder}")


if __name__ == "__main__":
    main()
