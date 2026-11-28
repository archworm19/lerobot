"""The vision probe (trained in simulation) on real wrist frames: how far its estimates are from making sense.

  uv run --extra felix_jr_sim python -m lerobot.felix_jr.sim2real.probe_real --heads <heads.pt> [--heads <heads.pt> ...]
      --out <dir> [--sessions bowl5 bowl6 bowl7 bowl8 ruler2] [--sheets attention attn_L9_q4] [--hub <dir>]

The real frames: the harness sessions' wrist frames (`harness/scratch/sessions/<name>/workspace.pkl`: the single
views and each wrist scan's), each with the head camera's cylinder fitted before it, prepared as the simulator renders
them (`docs/sim2real_grasp.md`): undistorted with the frame's calibrated lens, resized to 224 x 168. Every head of
every `--heads` file runs on them (`probe_train.load_heads`; DINOv2-S once a frame); the heads that correct a prior
(`refine_heads`) given each frame's head camera fit. Per head:

- **scan consistency** (no ground truth needed): a wrist scan's frames see one static object from a few wrist rolls;
  the head's estimates of its center, taken to the root frame through each frame's own pinch pose, should agree: the
  spread (the largest distance from their mean, mm), the median over the scans. The arm's own error between the
  frames is a few mm (`object_grasping.md`: the model's wrist roll 5 % off).
- **the radius** against the object's measured one (`MEASURED_DIAMETER_MM`; the sessions' notes);
- **the offset from the head camera's fit** in the pinch frame (median |x|, |y|, |z|, mm): a rough reference only (the
  head and the wrist cameras disagree by 1-3 cm: `object_grasping.md`, the wrist silhouettes).

The head camera's fits themselves are scored too ("the prior alone": the cylinder refinement's reference; its scans'
spread zero by construction, one fit for a scan's frames, and its offset from itself zero: its size the number to
read); `prior` gives a frame's fit as a prior.

Frames from the left arm are reported apart (the probe was trained on the right arm's camera, whose view the left's
mirrors). Writes `<out>/probe_real.json` and, for the `--sheets` heads, a sheet a session: each frame with the head's
cylinder (red) and the head camera's (blue), and the head's attention (summed over its queries).
"""

import argparse
import json
import pickle  # nosec B403: our own sessions' files
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .probe_train import (
    PRIOR_KINDS,
    HeadSpec,
    decode,
    dinov2_small,
    features,
    load_heads,
    resized,
    run_head,
    standardize,
)

SESSIONS_DIR = Path(__file__).resolve().parents[1] / "harness" / "scratch" / "sessions"
SESSIONS = ("bowl5", "bowl6", "bowl7", "bowl8", "ruler2")
# the object each session's frames are of, measured (`docs/sessions.md`): bowl4's white bottle's body (its cap wider),
# bowl8's chapstick, ruler2's Aleve bottle (tapered, 50-65 mm)
MEASURED_DIAMETER_MM = {"bowl5": 29.0, "bowl6": 29.0, "bowl7": 29.0, "bowl8": 17.5, "ruler2": 58.0}
W, H = 224, 168


@dataclass
class RealFrame:
    """A real wrist frame prepared as the simulator renders (224 x 168, undistorted), with what is known about it."""

    session: str
    label: str
    scan: str | None  # the wrist scan it belongs to, if any
    arm: str
    rgb: np.ndarray  # (H, W, 3) uint8
    k: np.ndarray  # (3, 3): its pinhole at 224 x 168
    cam_from_pinch: np.ndarray  # (4, 4)
    root_from_pinch: np.ndarray  # (4, 4)
    head_fit: tuple[
        np.ndarray, np.ndarray, float, float
    ]  # the head camera's cylinder: center, axis (pinch), r, h
    fit_id: str = ""  # the head camera fit it follows (frames after one fit: one static object)
    time: float = 0.0


def real_frames(sessions: Sequence[str], root: Path = SESSIONS_DIR) -> list[RealFrame]:
    """The sessions' wrist frames (the single views and the scans'), each after a head fit of a cylinder."""
    from lerobot.felix_jr.harness.primitives import Cylinder

    out = []
    for name in sessions:
        with open(root / name / "workspace.pkl", "rb") as fh:
            nodes = list(pickle.load(fh)["ws"].nodes.values())  # nosec B301: our own sessions' files
        fits = sorted(
            (n.obj.capture.timestamp, n)
            for n in nodes
            if type(n.obj).__name__ == "Object"
            and n.obj.capture is not None
            and any(isinstance(p, Cylinder) for p in n.obj.parts.values())
        )
        views: list[tuple[str, str | None, Any]] = []
        for n in nodes:
            if type(n.obj).__name__ == "WristView":
                views.append((n.id, None, n.obj))
            elif n.call == "wrist_scan":
                views += [(f"{n.id}.{i}", n.id, v) for i, v in enumerate(n.obj.views)]
        for label, scan, view in views:
            before = [n for t, n in fits if t <= view.timestamp]
            if not before:
                continue
            cyl = next(p for p in before[-1].obj.parts.values() if isinstance(p, Cylinder))
            rgb, k, cam_from_pinch = prepare(view)
            pinch_from_root = np.linalg.inv(view.root_from_pinch)
            center = cyl.bottom_root[0] + cyl.axis_root[0] * float(cyl.height[0]) / 2
            fit = (
                pinch_from_root[:3, :3] @ center + pinch_from_root[:3, 3],
                pinch_from_root[:3, :3] @ cyl.axis_root[0],
                float(cyl.radius[0]),
                float(cyl.height[0]),
            )
            out.append(
                RealFrame(
                    name,
                    label,
                    scan,
                    view.arm,
                    rgb,
                    k,
                    cam_from_pinch,
                    np.asarray(view.root_from_pinch),
                    fit,
                    f"{name}/{before[-1].id}",
                    float(view.timestamp),
                )
            )
    return out


def prepare(view: Any, size: tuple[int, int] = (W, H)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A `WristView` as the simulator renders: (RGB undistorted and resized, its pinhole, cam_from_pinch).

    At `size` (width, height).
    """
    import cv2

    k_full, dist = view.camera.matrix(), np.asarray(view.camera.coeffs)
    und = cv2.undistort(np.asarray(view.color), k_full, dist)
    k = k_full.copy()
    k[:2] *= size[0] / view.camera.width
    rgb = cv2.resize(und, tuple(size), interpolation=cv2.INTER_AREA)
    return rgb, k, np.linalg.inv(view.pinch_from_camera)


def chains(frames: Sequence[RealFrame], min_length: int = 3) -> dict[str, list[list[int]]]:
    """Sequences of frames of one static object, in order: each scan's and each run of single views.

    "scans": each wrist scan's frames; "views": each run of single views after one head camera fit, by time (the object
    stays put until it is picked, and a new fit follows any change).
    """
    scans: dict[str, list[int]] = {}
    views: dict[str, list[int]] = {}
    for i, f in enumerate(frames):
        if f.scan is not None:
            scans.setdefault(f"{f.session}/{f.scan}", []).append(i)
        else:
            views.setdefault(f.fit_id, []).append(i)
    order = {k: sorted(v, key=lambda i: int(frames[i].label.rsplit(".", 1)[1])) for k, v in scans.items()}
    by_time = {k: sorted(v, key=lambda i: frames[i].time) for k, v in views.items()}
    return {
        "scans": [v for v in order.values() if len(v) >= min_length],
        "views": [v for v in by_time.values() if len(v) >= min_length],
    }


def warm_started(
    frames: Sequence[RealFrame],
    chain_sets: dict[str, list[list[int]]],
    head: torch.nn.Module,
    spec: HeadSpec,
    scale: torch.Tensor,
    dino: torch.nn.Module,
    device: str,
) -> dict[int, np.ndarray]:
    """A prior head run along each chain, warm-started: each frame's prior the previous frame's estimate.

    The first frame's prior is its head camera fit; the next's the previous estimate, through the root frame (the
    previous pinch pose, then this one's). Returns each chained frame's estimate (8: center, axis, radius, height; its
    pinch frame).
    """
    out: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for chain in (c for cs in chain_sets.values() for c in cs):
            rgb = torch.from_numpy(np.stack([frames[i].rgb for i in chain])).to(device)
            feats = features(dino, rgb, spec.blocks)
            current = prior(frames[chain[0]])
            for j, i in enumerate(chain):
                if j:  # (the previous estimate, put in this frame's pinch frame)
                    before, now = frames[chain[j - 1]].root_from_pinch, frames[i].root_from_pinch
                    move = np.linalg.inv(now) @ before
                    current = np.concatenate(
                        [move[:3, :3] @ current[:3] + move[:3, 3], move[:3, :3] @ current[3:6], current[6:8]]
                    )
                p = torch.from_numpy(current.astype(np.float32))[None].to(device)
                one = {b: (c[j : j + 1], t[j : j + 1]) for b, (c, t) in feats.items()}
                d = decode(run_head(head, spec, one, standardize(p, scale), p), scale)
                current = np.concatenate(
                    [d["center"][0].cpu().numpy(), d["axis"][0].cpu().numpy(), d["size"][0].cpu().numpy()]
                )
                out[i] = current.copy()
    return out


def chain_scores(
    frames: Sequence[RealFrame], chain_sets: dict[str, list[list[int]]], center_pinch: dict[int, np.ndarray]
) -> dict[str, dict[str, float]]:
    """How much a static object's estimates move along each chain (root frame, mm).

    The spread (the farthest from their mean), median over the chains; the step (between consecutive frames), median
    over all steps.
    """
    out = {}
    for kind, cs in chain_sets.items():
        spreads, steps = [], []
        for chain in cs:
            pts = np.array(
                [
                    frames[i].root_from_pinch[:3, :3] @ center_pinch[i] + frames[i].root_from_pinch[:3, 3]
                    for i in chain
                ]
            )
            spreads.append(1000 * np.linalg.norm(pts - pts.mean(axis=0), axis=1).max())
            steps += list(1000 * np.linalg.norm(np.diff(pts, axis=0), axis=1))
        if cs:
            out[kind] = {
                "chains": len(cs),
                "frames": sum(len(c) for c in cs),
                "spread_mm": float(np.median(spreads)),
                "step_mm": float(np.median(steps)),
            }
    return out


def estimate(
    frames: Sequence[RealFrame],
    heads: dict[str, torch.nn.Module],
    specs: dict[str, HeadSpec],
    scale: torch.Tensor,
    dino: torch.nn.Module,
    device: str,
    batch: int = 32,
    priors: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Each head's estimates for `frames`: center, axis, size (pinch frame, m), in view; its attention (N, patches).

    The prior heads' priors: `priors` (N, 8: center, axis, radius, height; pinch frame), default each frame's head
    camera fit (`prior`).
    """
    out: dict[str, dict[str, list[np.ndarray]]] = {n: {} for n in heads}
    by_size: dict[tuple[int, int], list[str]] = {}
    for name in heads:  # (DINO once a batch for each size the heads read; the frames resized down to it)
        by_size.setdefault(specs[name].size, []).append(name)
    with torch.no_grad():
        for start in range(0, len(frames), batch):
            chunk = frames[start : start + batch]
            for size, names in by_size.items():
                blocks = tuple(sorted({b for n in names for b in specs[n].blocks}))
                rgb = resized(torch.from_numpy(np.stack([f.rgb for f in chunk])).to(device), size)
                feats = features(dino, rgb, blocks)
                # (the prior heads' prior: each frame's head camera fit)
                given = (
                    priors[start : start + batch]
                    if priors is not None
                    else np.stack([globals()["prior"](f) for f in chunk])
                )
                prior = torch.from_numpy(np.asarray(given, np.float32)).to(device)
                prior_z = standardize(prior, scale)
                for name in names:
                    head = heads[name]
                    d = decode(run_head(head, specs[name], feats, prior_z, prior), scale)
                    weights = getattr(head, "last_weights", None)
                    if (
                        weights is not None and weights.shape[-1] == 12 * 16
                    ):  # (over the patches; a sampling head's: its points)
                        d["attention"] = weights.float().sum(dim=1)
                    for k, v in d.items():
                        out[name].setdefault(k, []).append(v.float().cpu().numpy())
    return {n: {k: np.concatenate(v) for k, v in d.items()} for n, d in out.items()}


def prior(frame: RealFrame) -> np.ndarray:
    """The frame's head camera fit as a prior (8,: center, axis, radius, height; pinch frame), as `head_prior.priors`."""
    center, axis, radius, height = frame.head_fit
    return np.concatenate([center, axis, [radius, height]])


def head_fit_estimate(frames: Sequence[RealFrame]) -> dict[str, np.ndarray]:
    """The head camera's fits as if they were a head's estimates: the prior alone, the refinement's reference."""
    p = np.stack([prior(f) for f in frames])
    return {"center": p[:, :3], "axis": p[:, 3:6], "size": p[:, 6:8], "in_view": np.ones(len(frames), bool)}


def scores(frames: Sequence[RealFrame], est: dict[str, np.ndarray]) -> dict[str, Any]:
    """One head's numbers on `frames` (the module docstring)."""
    center = est["center"]
    root = np.array(
        [
            f.root_from_pinch[:3, :3] @ c + f.root_from_pinch[:3, 3]
            for f, c in zip(frames, center, strict=True)
        ]
    )
    spreads = []
    for scan in sorted({f.scan for f in frames if f.scan is not None}):
        idx = [i for i, f in enumerate(frames) if f.scan == scan]
        if len(idx) >= 3:
            pts = root[idx]
            spreads.append(float(1000 * np.linalg.norm(pts - pts.mean(axis=0), axis=1).max()))
    radius_err = np.array(
        [
            1000 * r - MEASURED_DIAMETER_MM[f.session] / 2
            for f, r in zip(frames, est["size"][:, 0], strict=True)
        ]
    )
    offset = 1000 * np.abs(center - np.array([f.head_fit[0] for f in frames]))
    return {
        "frames": len(frames),
        "scan_spread_mm": {"median": float(np.median(spreads)), "n_scans": len(spreads)} if spreads else None,
        "radius_error_mm": {
            "median": float(np.median(radius_err)),
            "median_abs": float(np.median(np.abs(radius_err))),
        },
        "height_mm_median": float(1000 * np.median(est["size"][:, 1])),
        "offset_from_head_fit_mm": dict(
            zip(("x", "y", "z"), np.median(offset, axis=0).round(1).tolist(), strict=True)
        ),
        "in_view": float(np.mean(est["in_view"])),
    }


def sheet(frames: Sequence[RealFrame], est: dict[str, np.ndarray], title: str, up: int = 2) -> np.ndarray:
    """Each frame: the head's cylinder (red) and the head camera's (blue) drawn on it, its attention beside it."""
    import cv2

    def ring(
        img: np.ndarray,
        center: np.ndarray,
        axis: np.ndarray,
        r: float,
        h: float,
        f: RealFrame,
        color: tuple[int, int, int],
    ) -> None:
        a = axis / max(np.linalg.norm(axis), 1e-9)
        u = np.cross(a, [1.0, 0.0, 0.0])
        u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([0.0, 1.0, 0.0])
        v = np.cross(a, u)
        t = np.linspace(0, 2 * np.pi, 40)
        k = f.k.copy()
        k[:2] *= up
        for end in (-0.5, 0.5):
            pts = center + end * h * a + r * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))
            c = pts @ f.cam_from_pinch[:3, :3].T + f.cam_from_pinch[:3, 3]
            if (c[:, 2] > 1e-3).all():
                uv = np.column_stack(
                    [k[0, 0] * c[:, 0] / c[:, 2] + k[0, 2], k[1, 1] * c[:, 1] / c[:, 2] + k[1, 2]]
                )
                cv2.polylines(img, [np.round(uv).astype(np.int32)], True, color, 1, cv2.LINE_AA)
        c = center @ f.cam_from_pinch[:3, :3].T + f.cam_from_pinch[:3, 3]
        if c[2] > 1e-3:
            cv2.circle(
                img,
                (int(k[0, 0] * c[0] / c[2] + k[0, 2]), int(k[1, 1] * c[1] / c[2] + k[1, 2])),
                3,
                color,
                -1,
            )

    tiles = []
    for i, f in enumerate(frames):
        img = cv2.cvtColor(cv2.resize(f.rgb, (W * up, H * up)), cv2.COLOR_RGB2BGR)
        ring(img, *f.head_fit, f, (255, 120, 0))
        ring(
            img,
            est["center"][i],
            est["axis"][i],
            float(est["size"][i, 0]),
            float(est["size"][i, 1]),
            f,
            (0, 0, 255),
        )
        r, h = 1000 * est["size"][i]
        for col, wd in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(
                img,
                f"{f.session} {f.label} ({f.arm}) {title}",
                (5, 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                col,
                wd,
            )
            cv2.putText(
                img,
                f"red: r {r:.0f} h {h:.0f} mm (true d {MEASURED_DIAMETER_MM.get(f.session, 2000 * f.head_fit[2]):.0f})",
                (5, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                col,
                wd,
            )
        tile = img
        if "attention" in est:
            m = est["attention"][i].reshape(12, 16)
            m = cv2.resize(m / max(m.max(), 1e-9), (W * up, H * up), interpolation=cv2.INTER_CUBIC).clip(0, 1)
            heat = cv2.applyColorMap((255 * m).astype(np.uint8), cv2.COLORMAP_INFERNO)
            tile = np.hstack(
                [
                    img,
                    cv2.addWeighted(
                        cv2.cvtColor(cv2.resize(f.rgb, (W * up, H * up)), cv2.COLOR_RGB2BGR),
                        0.45,
                        heat,
                        0.55,
                        0,
                    ),
                ]
            )
        tiles.append(tile)
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[j : j + cols]) for j in range(0, len(tiles), cols)])


def main(argv: list[str] | None = None) -> None:
    """The command line (the module docstring)."""
    import cv2

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--heads", type=Path, action="append", required=True, help="a probe_train heads.pt (again: more)"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sessions", nargs="+", default=list(SESSIONS))
    parser.add_argument(
        "--sheets", nargs="*", default=["attention"], help="heads to draw (default: attention)"
    )
    parser.add_argument("--hub", type=Path, default=None)
    parser.add_argument(
        "--warm-start",
        action="store_true",
        help="the prior heads also chained along scans and runs of views (each frame's prior the previous estimate)",
    )
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args(argv)
    frames = real_frames(args.sessions)
    right = [f for f in frames if f.arm == "right"]
    left = [f for f in frames if f.arm != "right"]
    dino = dinov2_small(args.device, args.hub)
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"frames": {"right": len(right), "left": len(left)}, "heads": {}}
    for group, fs in (("right", right), ("left", left)):  # (the prior alone: the reference)
        if fs:
            report["heads"].setdefault("head_fit (the prior alone)", {})[group] = scores(
                fs, head_fit_estimate(fs)
            )
    for path in args.heads:
        heads, specs, scale = load_heads(path, args.device)
        tag = path.parent.name
        for group, fs in (("right", right), ("left", left)):
            if not fs:
                continue
            est = estimate(fs, heads, specs, scale, dino, args.device)
            chain_sets = chains(fs) if args.warm_start and group == "right" else {}
            for name, e in est.items():
                report["heads"].setdefault(f"{tag}/{name}", {})[group] = scores(fs, e)
                if chain_sets and specs[name].kind in PRIOR_KINDS:
                    warm = warm_started(fs, chain_sets, heads[name], specs[name], scale, dino, args.device)
                    report.setdefault("warm_start", {})[f"{tag}/{name}"] = {
                        "independent": chain_scores(fs, chain_sets, {i: e["center"][i] for i in warm}),
                        "warm": chain_scores(fs, chain_sets, {i: w[:3] for i, w in warm.items()}),
                        "warm_radius_mm": float(1000 * np.median([w[6] for w in warm.values()])),
                        "warm_height_mm": float(1000 * np.median([w[7] for w in warm.values()])),
                    }
                if name in args.sheets and group == "right":
                    for session in sorted({f.session for f in fs}):
                        idx = [i for i, f in enumerate(fs) if f.session == session]
                        img = sheet([fs[i] for i in idx], {k: v[idx] for k, v in e.items()}, f"{tag}/{name}")
                        cv2.imwrite(
                            str(args.out / f"{tag}_{name}_{session}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85]
                        )
    (args.out / "probe_real.json").write_text(json.dumps(report, indent=1))
    if "warm_start" in report:
        print(
            "warm start (the root frame, mm): spread a chain / step between frames; independent -> warm-started"
        )
        for name, w in report["warm_start"].items():
            line = f"{name:34s}"
            for kind in ("scans", "views"):
                a, b = w["independent"].get(kind), w["warm"].get(kind)
                if a and b:
                    line += (
                        f"  {kind} ({a['chains']}, {a['frames']} frames): spread {a['spread_mm']:.1f} -> "
                        f"{b['spread_mm']:.1f}, step {a['step_mm']:.1f} -> {b['step_mm']:.1f}"
                    )
            print(line + f"; warm r {w['warm_radius_mm']:.0f} h {w['warm_height_mm']:.0f} mm")
    print(f"{len(right)} right-arm frames, {len(left)} left-arm")
    print(
        f"{'head':34s} {'scan spread':>12s} {'radius err':>11s} {'height':>7s}  offset from the head fit x/y/z"
    )
    for name, by in report["heads"].items():
        s = by.get("right")
        if s is None:
            continue
        spread = s["scan_spread_mm"]["median"] if s["scan_spread_mm"] else float("nan")
        o = s["offset_from_head_fit_mm"]
        print(
            f"{name:34s} {spread:10.1f}mm {s['radius_error_mm']['median']:+9.1f}mm {s['height_mm_median']:5.0f}mm"
            f"  {o['x']:.0f}/{o['y']:.0f}/{o['z']:.0f} mm"
        )


if __name__ == "__main__":
    main()
