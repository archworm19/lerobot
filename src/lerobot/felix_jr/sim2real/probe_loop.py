"""The closed-loop test of the vision probe: a teacher that sees the object only through the probe.

  python -m lerobot.felix_jr.sim2real.probe_loop <a run's train/ folder> --heads <probe_train's heads.pt>
      --pool <held-out pool .npz> --out <dir> [--worlds 4096] [--conditions truth truth_path probe ...] [--hub <dir>]

The teacher (a run's policy; experiment A's: its actor sees no finger contacts) plays one episode in every world from
fresh resets, every start pool equally likely, the wrist camera rendering (`render_bench.camera_cfg`). Its object
inputs (`object_in_root`, `object_in_pinch`: center and axis; `object_size`: radius and height) are replaced each step
according to the condition; everything else (physics, rewards, the success check) uses the true state:

- `truth`: none replaced (the run's own: the true pose with 1 mm of noise, the size with the episode's error);
- `truth_path`: the same values, computed here and written into the observation (the plumbing: matches `truth`);
- `probe`: the probe's estimate from the frame each step (`probe_train`'s attention head on frozen DINOv2-S); the pose
  in the root frame from it and the gripper's pose (the robot's own); out of view (its logit), the last estimate kept;
- `probe_frozen`: the probe's estimate at the episode's first frame, kept in the root frame (B1's situation);
- `matched_noise`: the truth plus noise as large and as correlated in time as the probe's errors (each axis of the
  pinch frame, the axis's components, the size: a first-order autoregression whose spread and step-to-step
  correlation are measured on the `probe` condition's own steps; it runs first);
- `probe_smoothed`: the probe's estimate averaged over steps in the root frame (an exponential average, `SMOOTH`);
- `probe_mean`: the running mean of the probe's estimates in the root frame while the object stands (restarted at the
  episode's start and while it is held: `student_train`'s filter);
- `student`: `student_train`'s student (`--student`) drives, given the probe's estimate as it was trained (filtered or
  not), its probe the student's own unless `--heads`/`--head` say otherwise; or `image_student`'s (its `kind`
  "image"), which reads the wrist frame itself, the actor's own columns and the head camera's simulated fit (below).

A prior head (`refine_heads`) starts from the head camera's fit, simulated: the truth plus `head_prior.HeadErrors`,
drawn at each episode's reset and kept in the root frame (held, it moves with the jaws). The frames are resized to the head's size (`--size`: what
is rendered).

The frame a step's estimate comes from is rendered at the end of the step before, after any reset: the same delay
as the true pose's. Reports per condition: held at the end and at any point, by start pool; how the episodes ended
(held, held then lost, never held); for the probe's conditions, its error along the episodes (pinch frame,
per axis, held and not) and at the step both fingers first touch, for episodes held at the end and not. Writes
`<out>/probe_loop.json`.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import mjlab_object as obj, mjlab_task as task
from .mjlab_object import rotate, rotate_inverse
from .pool_reset import pool_reset
from .probe_train import (
    PRIOR_KINDS,
    decode,
    dinov2_small,
    features,
    head_inputs,
    load_heads,
    resized,
    run_head,
    standardize,
)
from .refine import HELD_FRACTION
from .render_bench import SENSOR, camera_cfg
from .start_pool import POOLS
from .videos import make_video_env

CONDITIONS = (
    "truth",
    "truth_path",
    "probe",
    "probe_frozen",
    "matched_noise",
    "probe_smoothed",
    "probe_mean",
    "student",
)
OBJECT_TERMS = ("object_in_root", "object_in_pinch", "object_size")
SMOOTH = 0.5  # `probe_smoothed`: the new estimate's weight each step
# `matched_noise`'s columns (center 3, axis 3, radius, height) by name, to add its noise to some inputs only
COLUMNS = {"center_x": [0], "center_y": [1], "center_z": [2], "axis": [3, 4, 5], "radius": [6], "height": [7]}


class Probe:
    """A trained head on frozen DINOv2-S: wrist frames -> the object in the pinch frame and its size."""

    def __init__(self, heads: Path, device: str, hub: Path | None = None, head: str = "attention") -> None:
        """The head `head` of `heads` (`probe_train`'s heads.pt) and DINOv2-S."""
        trained, specs, self.scale = load_heads(heads, device)
        if head not in trained:
            raise ValueError(f"no head {head!r} in {heads} (there are {sorted(trained)})")
        self.head, self.spec = trained[head], specs[head]
        self.uses_prior = (
            self.spec.kind in PRIOR_KINDS
        )  # (its prior: the head camera's simulated fit, `Inputs`)
        self.dino = dinov2_small(device, hub)

    @torch.no_grad()
    def __call__(self, rgb: torch.Tensor, prior: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Center (N, 3), axis (N, 3), size (N, 2) in the pinch frame (m), in_view (N,), from frames (N, H, W, 3).

        The frames resized to the head's size; a prior head given `prior` (N, 8: the cylinder, pinch frame).
        """
        feats = features(self.dino, resized(rgb, self.spec.size), self.spec.blocks)
        if self.uses_prior:
            if prior is None:
                raise ValueError("this head corrects a prior: none given")
            return decode(
                run_head(self.head, self.spec, feats, standardize(prior, self.scale), prior), self.scale
            )
        return decode(self.head(*head_inputs(feats, self.spec)), self.scale)


def term_slices(env: Any, group: str = "actor") -> dict[str, slice]:
    """Each observation term's columns in `group`'s concatenated observation."""
    names = env.observation_manager.active_terms[group]
    dims = env.observation_manager.group_obs_term_dim[group]
    out, at = {}, 0
    for name, dim in zip(names, dims, strict=True):
        width = int(np.prod(dim))
        out[name] = slice(at, at + width)
        at += width
    return out


def _to_root(pos: torch.Tensor, quat: torch.Tensor, center: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """(N, 6): a pinch-frame center and axis in the root frame, the pinch at `pos`, `quat`."""
    return torch.cat([pos + rotate(quat, center), rotate(quat, axis)], dim=1)


def _to_pinch(pos: torch.Tensor, quat: torch.Tensor, root: torch.Tensor) -> torch.Tensor:
    """(N, 6): a root-frame center and axis (N, 6) in the pinch frame."""
    return torch.cat([rotate_inverse(quat, root[:, :3] - pos), rotate_inverse(quat, root[:, 3:])], dim=1)


class Inputs:
    """One condition's object inputs, step by step (the module docstring)."""

    def __init__(
        self,
        condition: str,
        env: Any,
        probe: Probe | None,
        noise_m: float,
        matched: dict[str, list[float]] | None = None,
        columns: tuple[str, ...] = tuple(COLUMNS),
    ) -> None:
        """`noise_m`: the run's pose noise (`truth_path`); `matched`: the probe's error spread and correlation."""
        self.condition, self.env, self.probe, self.noise_m = condition, env, probe, noise_m
        self.cyl = obj.of(env)
        n, dev = env.num_envs, env.device
        self.root = torch.zeros(n, 6, device=dev)  # (the probe's conditions: the estimate kept, root frame)
        self.size = torch.zeros(n, 2, device=dev)
        self.have = torch.zeros(n, dtype=torch.bool, device=dev)
        if matched is not None:
            mask = torch.zeros(8, device=dev)  # (the noise only in `columns`)
            for name in columns:
                mask[COLUMNS[name]] = 1.0
            self.sigma = mask * torch.tensor(matched["sigma"], device=dev)  # (8,): center 3, axis 3, size 2
            self.rho = torch.tensor(matched["rho"], device=dev)
            self.noise = self.sigma * torch.randn(n, 8, device=dev)
        self.last: dict[str, torch.Tensor] | None = None  # the probe's raw estimate this step
        self.prior_now: torch.Tensor | None = None  # (`prior_only`: this step's prior, the image student's)
        # (the image student's auxiliary cylinder, the step before's: what it sees, filmed in red; it acts on its
        # features, not on this)
        self.seen: dict[str, torch.Tensor] | None = None
        # a prior head's prior: the head camera's fit, drawn at each episode's reset (the truth plus `HeadErrors`, as
        # in training), kept in the root frame (N, 8: centre, axis, radius, height)
        self.prior_root = torch.zeros(n, 8, device=dev)
        # (held, it moves with the jaws: kept in the pinch frame of the grasp; `student_train.carried_priors`)
        self.prior_jaws = torch.zeros(n, 6, device=dev)
        self.prior_held = torch.zeros(n, dtype=torch.bool, device=dev)
        self.generator = np.random.default_rng(0)
        # `probe_mean`: the running mean of the estimates in the root frame while the object stands (N, 8; counts)
        self.total = torch.zeros(n, 8, device=dev)
        self.count = torch.zeros(n, device=dev)

    def __call__(self, fresh: torch.Tensor) -> dict[str, torch.Tensor] | None:
        """The object inputs for this step (None: leave the observation as it is); `fresh`: worlds just reset."""
        env, cyl, c = self.env, self.cyl, self.condition
        if c == "truth":
            return None
        pos, quat = task.pinch_pose(env)
        if c == "truth_path":
            g = torch.tensor([self.noise_m] * 3 + [self.noise_m / 10] * 3, device=env.device)
            return {
                "object_in_root": cyl.in_root(env) + g * torch.randn_like(g.expand(env.num_envs, 6)),
                "object_in_pinch": cyl.in_pinch(env) + g * torch.randn_like(g.expand(env.num_envs, 6)),
                "object_size": cyl.size(env, estimated=True),
            }
        if c == "matched_noise":
            self.noise[fresh] = self.sigma * torch.randn(int(fresh.sum()), 8, device=env.device)
            step = self.sigma * torch.sqrt(1 - self.rho**2) * torch.randn_like(self.noise)
            self.noise = torch.where(fresh[:, None], self.noise, self.rho * self.noise + step)
            truth = cyl.in_pinch(env)
            center = truth[:, :3] + self.noise[:, :3]
            axis = torch.nn.functional.normalize(truth[:, 3:] + self.noise[:, 3:6], dim=1)
            size = cyl.size(env) + self.noise[:, 6:]
            return {
                "object_in_root": _to_root(pos, quat, center, axis),
                "object_in_pinch": torch.cat([center, axis], dim=1),
                "object_size": size,
            }
        if c == "prior_only":  # (the image student reads the frame itself: only the head's fit kept for it)
            self.prior_now = self._prior(fresh, pos, quat)
            return None
        assert self.probe is not None
        rgb = env.scene.sensors[SENSOR].data.rgb
        if getattr(self.probe, "uses_prior", False):
            est = self.probe(rgb, self._prior(fresh, pos, quat))
        else:
            est = self.probe(rgb)
        self.last = est
        seen = est["in_view"]
        new_root = _to_root(pos, quat, est["center"], est["axis"])
        if c == "probe":
            take = seen | ~self.have | fresh
        elif c == "probe_frozen":
            take = fresh | ~self.have
        elif c == "probe_smoothed":
            take = seen | ~self.have | fresh
            blend = ~fresh & self.have
            mixed = SMOOTH * new_root + (1 - SMOOTH) * self.root
            mixed[:, 3:] = torch.nn.functional.normalize(mixed[:, 3:], dim=1)
            new_root = torch.where(blend[:, None], mixed, new_root)
            est = dict(
                est,
                size=torch.where(
                    blend[:, None], SMOOTH * est["size"] + (1 - SMOOTH) * self.size, est["size"]
                ),
            )
        elif c == "probe_mean":
            # (the running mean of the estimates while the object stands; reset at the episode's start and while it is
            # held, when it moves with the jaws: then each frame's own; the grasp is the simulator's `held`)
            holding = task.held(env, cyl) > 0
            restart = fresh | holding
            self.total = torch.where(restart[:, None], torch.zeros_like(self.total), self.total)
            self.count = torch.where(restart, torch.zeros_like(self.count), self.count)
            now = torch.cat([new_root, est["size"]], dim=1)
            standing = ~holding
            self.total = self.total + torch.where(standing[:, None], now, torch.zeros_like(now))
            self.count = self.count + standing.float()
            mean = self.total / self.count.clamp(min=1)[:, None]
            mean[:, 3:6] = torch.nn.functional.normalize(mean[:, 3:6], dim=1)
            averaged = torch.where(standing[:, None], mean, now)
            new_root = averaged[:, :6]
            est = dict(est, size=averaged[:, 6:8])
            take = torch.ones_like(fresh)
        else:
            raise ValueError(f"no condition {c!r} (there are {CONDITIONS})")
        self.root = torch.where(take[:, None], new_root, self.root)
        self.size = torch.where(take[:, None], est["size"], self.size)
        self.have |= take
        return {
            "object_in_root": self.root.clone(),
            "object_in_pinch": _to_pinch(pos, quat, self.root),
            "object_size": self.size.clone(),
        }

    def _prior(self, fresh: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
        """The head camera's simulated fit for each world, in this step's pinch frame (N, 8); drawn again at a reset."""
        from .head_prior import UP, HeadErrors, episode_errors

        k = int(fresh.sum())
        if k:
            err = episode_errors(1, k, HeadErrors(), self.generator)
            dev = self.prior_root.device
            truth = self.cyl.in_root(self.env)[fresh]
            size = self.cyl.size(self.env)[fresh]
            weak = torch.as_tensor(err.weak[0], device=dev)
            mean_size = size.mean(dim=0, keepdim=True).expand_as(size)
            radius = torch.where(
                weak, mean_size[:, 0], size[:, 0] + torch.as_tensor(err.d_radius[0], device=dev)
            )
            height = torch.where(
                weak, mean_size[:, 1], size[:, 1] + torch.as_tensor(err.d_height[0], device=dev)
            )
            centre = truth[:, :3] + torch.as_tensor(err.offset[0], device=dev, dtype=truth.dtype)
            up = torch.as_tensor(UP, device=dev, dtype=truth.dtype).expand(k, 3)
            self.prior_root[fresh] = torch.cat(
                [centre, up, radius.clamp(min=0.004)[:, None], height.clamp(min=0.02)[:, None]], dim=1
            ).float()
        self.prior_held &= ~fresh
        holding = (task.held(self.env, self.cyl) > 0) & ~fresh
        r = self.prior_root
        standing = _to_pinch(pos, quat, r[:, :6])
        grasped = holding & ~self.prior_held
        self.prior_jaws = torch.where(grasped[:, None], standing, self.prior_jaws)
        released = ~holding & self.prior_held
        if released.any():
            back = _to_root(pos, quat, self.prior_jaws[:, :3], self.prior_jaws[:, 3:])
            self.prior_root[:, :6] = torch.where(released[:, None], back, self.prior_root[:, :6])
            standing = _to_pinch(pos, quat, self.prior_root[:, :6])
        self.prior_held = holding
        pinch = torch.where(holding[:, None], self.prior_jaws, standing)
        return torch.cat([pinch, self.prior_root[:, 6:8]], dim=1)


FILM_COLUMNS = 4
TRUE_COLOR, TOLD_COLOR = (0, 220, 0), (255, 40, 40)  # (RGB) the true object's axis, what the policy was told


class Film:
    """The first worlds filmed: the side view over the wrist frame, the true axis and the told one drawn.

    Each world a tile: its side view (`videos.SideView`, labelled) over the wrist frame the probe saw, the true object's
    axis (green) and the one the policy was told (red) drawn on it.
    """

    def __init__(self, env: Any, worlds: int, path: Path, title: str) -> None:
        """The renderer, the wrist camera's projection (the model's, undistorted, at the frames' size), the writer."""
        import cv2

        from lerobot.felix_jr.calibration.merge_urdf import wrist_camera_frame
        from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel, pinch_frame
        from lerobot.felix_jr.harness import api

        from .videos import TILE, SideView

        self.env, self.k, self.title, self.tile = env, min(worlds, env.num_envs), title, TILE
        self.view = SideView(env)
        model = XleRobotModel.load(api.MODEL)
        q = model.joint_vector()
        self.cam_from_pinch = np.linalg.inv(
            np.linalg.inv(model.frame_pose(pinch_frame("right"), q))
            @ model.frame_pose(wrist_camera_frame("right"), q)
        )
        self.lens = model.wrist_cameras["right"]
        self.outcome: list[str] = [""] * self.k
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = -(-self.k // FILM_COLUMNS)
        size = (TILE[0] * min(self.k, FILM_COLUMNS), 2 * TILE[1] * rows)
        fps = max(1, int(round(1.0 / env.step_dt)))
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.path = path

    def _axis(self, img: np.ndarray, pose: np.ndarray, height: float, color: tuple[int, int, int]) -> None:
        """A pinch-frame center and axis (6,) drawn on the wrist frame `img`: the axis over the height, the center."""
        import cv2

        h, w = img.shape[:2]
        s = w / self.lens.width
        pts = np.array([pose[:3], pose[:3] + pose[3:] * height / 2, pose[:3] - pose[3:] * height / 2])
        cam = pts @ self.cam_from_pinch[:3, :3].T + self.cam_from_pinch[:3, 3]
        if (cam[:, 2] <= 1e-3).any():
            return
        uv = np.column_stack(
            [
                self.lens.fx * s * cam[:, 0] / cam[:, 2] + self.lens.ppx * s,
                self.lens.fy * s * cam[:, 1] / cam[:, 2] + self.lens.ppy * s,
            ]
        )
        p = np.round(uv).astype(int)
        cv2.line(img, tuple(p[1]), tuple(p[2]), color, 1, cv2.LINE_AA)
        cv2.circle(img, tuple(p[0]), 3, color, -1, cv2.LINE_AA)

    def frame(
        self, step: int, pools: Any, told: dict[str, torch.Tensor] | None, ended: list[str | None]
    ) -> None:
        """This step's tiles written."""
        import cv2

        from .videos import _label, label

        env, k = self.env, self.k
        cyl = obj.of(env)
        side = self.view.tiles(range(k))
        rgb = env.scene.sensors[SENSOR].data.rgb[:k].cpu().numpy().copy()
        truth = cyl.in_pinch(env)[:k].cpu().numpy()
        size = cyl.size(env)[:k].cpu().numpy()
        said = None if told is None else told["object_in_pinch"][:k].cpu().numpy()
        said_size = (
            None if told is None or "object_size" not in told else told["object_size"][:k].cpu().numpy()
        )
        tiles = []
        for w in range(k):
            reason = ended[w]
            end = None if reason is None else reason + (f", {self.outcome[w]}" if self.outcome[w] else "")
            label(side[w], env, w, str(pools[w]), step, end, self.title)
            wrist = rgb[w]
            self._axis(wrist, truth[w], float(size[w, 1]), TRUE_COLOR)
            lines = []
            if said is not None:
                self._axis(
                    wrist,
                    said[w],
                    float(said_size[w, 1] if said_size is not None else size[w, 1]),
                    TOLD_COLOR,
                )
                e = 1000 * (said[w, :3] - truth[w, :3])
                lines.append((f"told - true (mm) x {e[0]:+.0f} y {e[1]:+.0f} z {e[2]:+.0f}", (255, 255, 255)))
            wrist = cv2.resize(wrist, self.tile, interpolation=cv2.INTER_LINEAR)
            _label(wrist, [("wrist: green true, red told", (255, 255, 255)), *lines])
            tiles.append(np.vstack([side[w], wrist]))
        while len(tiles) % FILM_COLUMNS and len(tiles) > FILM_COLUMNS:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i : i + FILM_COLUMNS]) for i in range(0, len(tiles), FILM_COLUMNS)]
        self.writer.write(cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        """The video finished."""
        self.writer.release()
        self.view.close()


def run(
    env: Any,
    wrapped: Any,
    policy: Any,
    inputs: Inputs,
    seed: int,
    steps: int | None = None,
    film: Film | None = None,
) -> dict[str, Any]:
    """One episode in every world from fresh resets under `inputs`; the report (the module docstring).

    `film`: its first worlds filmed.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    cyl = inputs.cyl
    cols = term_slices(env)
    missing = [
        t for t in OBJECT_TERMS[:2] if t not in cols
    ]  # (the size: only an actor of several sizes has it)
    if missing:
        raise ValueError(f"the actor has no {missing} to replace (it has {sorted(cols)})")
    obs, _ = wrapped.reset()
    term = pool_reset(env)
    if term is None:
        raise ValueError("the closed-loop test needs an environment whose starts are a pool's")
    which = np.array(term.pools_of_worlds())
    n, dev = env.num_envs, env.device
    ever = torch.zeros(n, dtype=torch.bool, device=dev)
    done = torch.zeros_like(ever)
    held_at_end = torch.zeros_like(ever)
    first_touch: list[torch.Tensor | None] = [None] * n
    touched = torch.zeros_like(ever)
    # a step: (the estimate's error, pinch frame (N, 8); counted (N,): episode running, not just reset; held (N,))
    errors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    fresh = torch.ones(n, dtype=torch.bool, device=dev)
    holding = task.held(env, cyl) > 0
    # why each world's hold last broke (not by its episode ending): (lowered, a finger off, tilted past held's limit)
    broke = torch.zeros(n, 3, dtype=torch.bool, device=dev)
    film_ended: list[str | None] = [None] * (film.k if film else 0)
    with torch.inference_mode():
        for step in range(steps or int(env.max_episode_length)):
            new = inputs(fresh)
            if film is not None:
                film.frame(step, which, new if new is not None else inputs.seen, film_ended)
            if new is not None:
                actor = obs["actor"].clone()
                for name, value in new.items():
                    if name in cols:
                        actor[:, cols[name]] = value
                obs["actor"] = actor
            if inputs.last is not None:
                truth = torch.cat([cyl.in_pinch(env), cyl.size(env)], dim=1)
                est = torch.cat([inputs.last["center"], inputs.last["axis"], inputs.last["size"]], dim=1)
                errors.append(((est - truth).cpu().numpy(), (~done).cpu().numpy(), holding.cpu().numpy()))
                both = (task.both_fingers(env) > 0) & ~touched & ~done
                for i in torch.nonzero(both).flatten().tolist():
                    first_touch[i] = (est - truth)[i].cpu()
                touched |= both
            before = holding
            obs, _, dones, _ = wrapped.step(policy(obs))
            holding = task.held(env, cyl) > 0
            ended = dones.bool() & ~done
            lost = before & ~holding & ~dones.bool() & ~done
            if lost.any():
                why = torch.stack(
                    [
                        task.rise(env, cyl) < HELD_FRACTION,
                        task.both_fingers(env) <= 0,
                        ~cyl.upright(env, task.HELD_MAX_TILT_DEG),
                    ],
                    dim=1,
                )
                broke = torch.where(lost[:, None], why, broke)
            held_at_end |= ended & before
            ever |= (holding & ~done & ~ended) | (ended & before)
            done |= ended
            fresh = dones.bool()
            if film is not None:
                from .videos import end_reasons

                end_reasons(env, ended.cpu().numpy()[: film.k], film_ended)
                for w in np.flatnonzero(ended.cpu().numpy()[: film.k]):
                    film.outcome[w] = (
                        "held" if bool(held_at_end[w]) else "lost" if bool(ever[w]) else "never held"
                    )
        held_at_end |= ~done & holding
    out: dict[str, Any] = {"worlds": n}
    for name in ("all", *POOLS):
        mask = np.ones(n, bool) if name == "all" else which == name
        if mask.any():
            m = torch.as_tensor(mask, device=dev)
            out[name] = {
                "n": int(mask.sum()),
                "held_at_end": float(held_at_end[m].float().mean()),
                "held_ever": float(ever[m].float().mean()),
            }
    end = held_at_end.cpu().numpy()
    ev = ever.cpu().numpy()
    out["ended"] = {
        "held": float(end.mean()),
        "held_then_lost": float((ev & ~end).mean()),
        "never_held": float((~ev).mean()),
    }
    lost_worlds = ev & ~end
    why = broke.cpu().numpy()[lost_worlds]
    if len(why):
        # (a hold can break for several at once; and an episode can end lost without a recorded break: as it ended)
        out["lost_why"] = {
            "n": int(lost_worlds.sum()),
            "lowered": float(why[:, 0].mean()),
            "a_finger_off": float(why[:, 1].mean()),
            "tilted_past_held_limit": float(why[:, 2].mean()),
            "only_tilted": float((why[:, 2] & ~why[:, 0] & ~why[:, 1]).mean()),
            "none_recorded": float((~why.any(axis=1)).mean()),
        }
    if errors:
        out["probe_error"] = _error_report(errors, first_touch, end)
    return out


AXES = ("x", "y", "z")


def _error_report(
    errors: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    first_touch: list[torch.Tensor | None],
    end: np.ndarray,
) -> dict[str, Any]:
    """The estimate's error along the episodes and at first touch; the columns' spread and correlation.

    The error in the pinch frame (mm), held and not; each column's spread and step-to-step correlation (center 3, axis
    3, size 2: for `matched_noise`).
    """
    e = np.stack([x for x, _, _ in errors])  # (T, N, 8)
    ok = np.stack([v for _, v, _ in errors])  # (T, N)
    h = np.stack([y for _, _, y in errors]).astype(bool)
    flat, flat_held = e[ok], h[ok]
    rep: dict[str, Any] = {}
    for label, m in (("not_held", ~flat_held), ("held", flat_held)):
        if not m.any():
            continue
        rep[label] = {
            f"center_{a}_mm": {
                "median_abs": float(np.median(np.abs(1000 * flat[m, i]))),
                "bias": float(1000 * flat[m, i].mean()),
            }
            for i, a in enumerate(AXES)
        }
        rep[label]["radius_mm_median_abs"] = float(np.median(np.abs(1000 * flat[m, 6])))
        rep[label]["height_mm_median_abs"] = float(np.median(np.abs(1000 * flat[m, 7])))
    pair = ok[:-1] & ok[1:]  # (the same episode at consecutive steps: a world counts until it ends)
    a, b = e[:-1][pair], e[1:][pair]
    rho = [float(np.corrcoef(a[:, k], b[:, k])[0, 1]) for k in range(8)]
    rep["matched"] = {
        "sigma": [float(s) for s in flat.std(axis=0)],
        "rho": [float(np.clip(r, 0.0, 0.999)) for r in rho],
    }
    touch = [(t.numpy(), bool(end[i])) for i, t in enumerate(first_touch) if t is not None]
    if touch:
        ft = np.array([t for t, _ in touch])
        held = np.array([k for _, k in touch])
        rep["at_first_touch"] = {
            label: {
                "n": int(m.sum()),
                **{
                    f"center_{ax}_mm_median_abs": float(np.median(np.abs(1000 * ft[m, i])))
                    for i, ax in enumerate(AXES)
                },
            }
            for label, m in (("held_at_end", held), ("not_held_at_end", ~held))
            if m.any()
        }
    return rep


def _student_policy(student: Any) -> Any:
    """The student as the loop's policy: its action from the actor's observation (the object's columns replaced)."""

    def act(obs: Any) -> torch.Tensor:
        with torch.no_grad():
            return student(obs["actor"].float())

    return act


def _image_student_policy(student: Any, info: dict[str, Any], env: Any, inputs: Inputs, dino: Any) -> Any:
    """The image student as the loop's policy: the wrist frame, the actor's own columns and the head's fit."""
    from .image_student import patches_of
    from .probe_train import decode

    cols = torch.as_tensor(info["columns"], device=env.device)
    size, blocks = tuple(info["size"]), tuple(info["blocks"])

    def act(obs: Any) -> torch.Tensor:
        assert inputs.prior_now is not None
        with torch.no_grad():
            rgb = resized(env.scene.sensors[SENSOR].data.rgb, size)
            action, aux = student(
                patches_of(dino, rgb, blocks), obs["actor"].float()[:, cols], inputs.prior_now
            )
            d = decode(aux, student.cylinder_scale)
            inputs.seen = {
                "object_in_pinch": torch.cat([d["center"], d["axis"]], dim=1),
                "object_size": d["size"],
            }
            return action

    return act


def main(argv: list[str] | None = None) -> None:
    """The command line (the module docstring)."""
    from mjlab.rl import MjlabOnPolicyRunner

    from .train import runner_cfg

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("train_dir", type=Path)
    parser.add_argument(
        "--heads", type=Path, default=None, help="the probe (default: the student's, with --student)"
    )
    parser.add_argument(
        "--student",
        type=Path,
        default=None,
        help="`student_train`'s student.pt: the `student` condition's policy",
    )
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", default="model_final.pt")
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    parser.add_argument("--size", type=int, nargs=2, default=[224, 168], metavar=("W", "H"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hub", type=Path, default=None)
    parser.add_argument(
        "--head", default=None, help="which of the heads.pt's heads to use (default: attention)"
    )
    parser.add_argument("--appearance", action="store_true", help="the look randomized (`appearance`)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None, help="cap the episodes (a check; default: whole)")
    parser.add_argument(
        "--matched-from",
        type=Path,
        default=None,
        help="a probe_loop.json whose `probe` run's error statistics to use",
    )
    parser.add_argument(
        "--matched-sets",
        nargs="+",
        default=[],
        metavar="COL,COL",
        help=f"also `matched_noise` on these columns only, one run a set ({', '.join(COLUMNS)})",
    )
    parser.add_argument(
        "--film", type=int, default=0, help="film this many worlds of each `--film-conditions` run"
    )
    parser.add_argument("--film-conditions", nargs="+", default=["truth", "probe"])
    args = parser.parse_args(argv)
    student: Any = None
    student_info: dict[str, Any] | None = None
    image = False
    if args.student is not None:
        image = torch.load(args.student, map_location="cpu", weights_only=False).get("kind") == "image"
        if image:
            from .image_student import load_image_student

            student, student_info = load_image_student(args.student, args.device)
        else:
            from .student_train import load_student

            student, student_info = load_student(args.student, args.device)
            args.heads = args.heads or Path(student_info["heads"])
            args.head = args.head or student_info["head"]
    if "student" in args.conditions and student is None:
        parser.error("the student condition needs --student")
    probe_conditions = [c for c in args.conditions if c.startswith("probe") or (c == "student" and not image)]
    if args.heads is None and (probe_conditions or "matched_noise" in args.conditions or args.matched_sets):
        parser.error("--heads (or a cylinder-slot --student)")
    args.head = args.head or "attention"
    settings = json.loads((args.train_dir / "settings.json").read_text())
    env, wrapped = make_video_env(
        settings,
        args.worlds,
        args.device,
        args.pool,
        sensors=(camera_cfg(*args.size),),
        appearance=args.appearance,
    )
    runner = MjlabOnPolicyRunner(wrapped, asdict(runner_cfg(1, 0, "tensorboard", 1, 24)), None, args.device)
    runner.load(str(args.train_dir / args.checkpoint), map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    given = (
        json.loads(args.matched_from.read_text())["probe"]["probe_error"]["matched"]
        if args.matched_from
        else None
    )
    needs_probe = bool(probe_conditions) or (
        given is None and ("matched_noise" in args.conditions or args.matched_sets)
    )
    probe = Probe(args.heads, args.device, args.hub, args.head) if needs_probe else None
    dino = None
    if image and "student" in args.conditions:
        from .probe_train import dinov2_small

        dino = probe.dino if probe is not None else dinov2_small(args.device, args.hub)
    noise_m = float(settings.get("object_noise_m", 0.001))
    # (`matched_noise` takes the probe's error statistics from the `probe` condition: that runs first)
    order = sorted(args.conditions, key=lambda c: (c == "matched_noise", CONDITIONS.index(c)))
    if given is None and ("matched_noise" in order or args.matched_sets) and "probe" not in order:
        order.insert(0, "probe")
    sets = {f"matched_noise[{s}]": tuple(s.split(",")) for s in args.matched_sets}
    for cols in sets.values():
        unknown = set(cols) - set(COLUMNS)
        if unknown:
            parser.error(f"no columns {sorted(unknown)} (there are {list(COLUMNS)})")
    order += list(sets)
    results: dict[str, Any] = {"settings": vars(args) | {"train_dir": str(args.train_dir)}}
    args.out.mkdir(parents=True, exist_ok=True)
    for c in order:
        started = time.perf_counter()
        kind, cols = ("matched_noise", sets[c]) if c in sets else (c, tuple(COLUMNS))
        drive = policy
        if kind == "student" and image:  # (the frame itself, the actor's own columns, the head's fit)
            kind = "prior_only"
        elif (
            kind == "student"
        ):  # (the student's own inputs: the probe's estimate, filtered as it was trained)
            assert student is not None and student_info is not None
            kind = "probe_mean" if student_info.get("filter") == "mean" else "probe"
            drive = _student_policy(student)
        matched = None
        if kind == "matched_noise":
            matched = given or results.get("probe", {}).get("probe_error", {}).get("matched")
        inputs = Inputs(kind, env, probe, noise_m, matched, cols)
        if kind == "prior_only":
            assert student_info is not None
            drive = _image_student_policy(student, student_info, env, inputs, dino)
        film = (
            Film(env, args.film, args.out / f"film_{c}.mp4", c)
            if args.film and c in args.film_conditions
            else None
        )
        try:
            r = run(
                env,
                wrapped,
                drive,
                inputs,
                args.seed,
                args.steps,
                film,
            )
        finally:
            if film is not None:
                film.close()
        r["seconds"] = time.perf_counter() - started
        results[c] = r
        print(
            f"{c}: held at the end {100 * r['all']['held_at_end']:.1f} % (held ever {100 * r['all']['held_ever']:.1f}); "
            + ", ".join(f"{p} {100 * r[p]['held_at_end']:.1f}" for p in POOLS if p in r)
            + f" ({r['seconds']:.0f} s)",
            flush=True,
        )
        (args.out / "probe_loop.json").write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
