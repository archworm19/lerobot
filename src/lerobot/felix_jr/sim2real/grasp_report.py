"""A checkpoint's grasps broken down: by the planned grasp and the object, the depth it grasps at, pushes' survival.

  python -m lerobot.felix_jr.sim2real.grasp_report <a run's train/ folder> --bank <bank.jsonl>
      [--checkpoint model_final.pt] [--worlds 4096] [--episode-s 12] [--push-weights 0,0.25,0.5,0.75,1.0]
      [--max-diameter-mm 50] [--out <file.json>]

For each push size (`--push-weights`, shares of the object's weight; 0: none), one episode in every world of the run's
held-out pool (`videos.make_video_env`, every start pool equally likely; a push: `pushes.HeldPushes`' test, horizontal,
0.3 s, 1 s into the hold), recording per world its start (its bank anchor: the placement and the planned grasp,
`starts.bank_anchors` with the pool's placements), held at the end, and the object in the jaws at its first hold. The
depth grasped (the object's axis back from the fixed fingertip, along the fingers) is read from the pinch frame through
a line fitted on the in-jaws starts, which begin at their planned depth (`bank`'s `depth`). Printed, for all objects and
for those up to `--max-diameter-mm` (the claw's range: wider ones hold poorly whatever the policy):

- held at the end by start pool, the object's diameter, height and mass, the planned grasp's depth and angle from
  horizontal;
- from attack and at-object starts: the depth grasped against the plan (median, the shift, their correlation) and held
  at the end by the depth grasped (does the policy go deep, and does deep hold);
- with pushes: held at the end by push size, by diameter and by the depth grasped.

`docs/rl_experiments.md` (2026-11-29): the first teachers grasped from attack 4 mm shallower than planned, and shallow
grasps held worst, more so under pushes.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .start_pool import POOLS

DEPTH_BINS_MM = (0, 8, 16, 24, 60)
DIAMETER_BINS_MM = (15, 25, 35, 45, 52, 60)
HEIGHT_BINS_MM = (40, 80, 120, 160, 200)
MASS_BINS_G = (20, 50, 80, 110, 150)


def run_episodes(
    train_dir: Path, checkpoint: str, worlds: int, episode_s: float, push_weight: float, device: str
) -> dict[str, np.ndarray]:
    """One episode in every held-out world (a push of `push_weight` x the weight, 0: none): per-world arrays."""
    import torch
    from mjlab.rl import MjlabOnPolicyRunner

    from . import mjlab_object as obj, mjlab_task as task
    from .pool_reset import pool_reset
    from .train import runner_cfg
    from .videos import make_video_env

    settings = json.loads((train_dir / "settings.json").read_text())
    pushes = (
        {"test": True, "at_s": 1.0, "weight_scale": (push_weight, push_weight), "duration_s": (0.3, 0.3)}
        if push_weight > 0
        else None
    )
    env, wrapped = make_video_env(settings, worlds, device, episode_s=episode_s, pushes=pushes)
    runner = MjlabOnPolicyRunner(wrapped, asdict(runner_cfg(1, 0, "tensorboard", 1, 24)), None, device)
    runner.load(str(train_dir / checkpoint), map_location=device)
    policy = runner.get_inference_policy(device=device)
    obs, _ = wrapped.reset()
    term = pool_reset(env)
    assert term is not None
    rows = term.rows.clone()
    cyl = obj.of(env)
    n, dev = env.num_envs, env.device
    at_reset = cyl.in_pinch(env).clone()
    first = torch.full((n, 6), float("nan"), device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    got, held_end, ever = torch.zeros_like(done), torch.zeros_like(done), torch.zeros_like(done)
    holding = task.held(env, cyl) > 0
    with torch.inference_mode():
        for _ in range(int(env.max_episode_length)):
            new = holding & ~got & ~done
            first = torch.where(new[:, None], cyl.in_pinch(env), first)
            got |= new
            before = holding
            obs, _, dones, _ = wrapped.step(policy(obs))
            holding = task.held(env, cyl) > 0
            ended = dones.bool() & ~done
            held_end |= ended & before
            ever |= (holding & ~done & ~ended) | (ended & before)
            done |= ended
        held_end |= ~done & holding
    out = {
        "rows": rows,
        "at_reset": at_reset,
        "first": first,
        "held_end": held_end,
        "ever": ever,
    }
    arrays = {k: v.cpu().numpy() for k, v in out.items()}
    env.close()
    return arrays


def axis_offset(pose: np.ndarray) -> np.ndarray:
    """The pinch point to the object's axis (mm, pinch frame), of centre-and-axis poses (N, 6)."""
    c, a = pose[:, :3], pose[:, 3:]
    along = (c * a).sum(axis=1, keepdims=True)
    return 1000 * (c - along * a)


def depth_fit(
    at_reset: np.ndarray, planned_mm: np.ndarray, in_jaws: np.ndarray
) -> tuple[float, float, float]:
    """(slope, intercept, rms mm): the planned depth from the axis offset along the fingers, on the in-jaws starts."""
    z = axis_offset(at_reset[in_jaws])[:, 2]
    a, b = np.polyfit(z, planned_mm[in_jaws], 1)
    r = planned_mm[in_jaws] - (a * z + b)
    return float(a), float(b), float(np.sqrt((r**2).mean()))


def _rate(ok: np.ndarray, m: np.ndarray) -> dict[str, Any]:
    return {"n": int(m.sum()), "held": float(ok[m].mean()) if m.any() else float("nan")}


def _bins(values: np.ndarray, edges: tuple[float, ...], ok: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    return {
        f"{max(lo, 0):g}-{hi:g}": _rate(ok, mask & (values >= lo) & (values < hi))
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    }


def report(
    episodes: dict[float, dict[str, np.ndarray]],
    pool: Any,
    anchors: list[dict[str, Any]],
    max_diameter_mm: float,
) -> dict[str, Any]:
    """The breakdowns (the module docstring) of `episodes` (by push weight; 0 among them for the depth analysis)."""
    base = episodes[min(episodes)]
    rows = base["rows"]

    def of(rows: np.ndarray) -> dict[str, np.ndarray]:
        a = [anchors[int(pool.anchor[r])] for r in rows]
        return {
            "kind": np.array([str(pool.pool[r]) for r in rows]),
            "planned": 1000 * np.array([x["anchor"]["depth"] for x in a]),
            "psi": np.array([x["anchor"]["params"]["psi"] for x in a]),
            "diameter": 2000 * np.array([x["placement"]["radius"] for x in a]),
            "height": 1000 * np.array([x["placement"]["height"] for x in a]),
            "mass": 1000 * np.array([x["placement"]["mass_kg"] for x in a]),
        }

    info = of(rows)
    slope, intercept, rms = depth_fit(base["at_reset"], info["planned"], info["kind"] == "in_jaws")
    out: dict[str, Any] = {"depth_fit": {"slope": slope, "intercept_mm": intercept, "rms_mm": rms}}
    for label, cut in (("all", np.inf), (f"up_to_{max_diameter_mm:g}_mm", max_diameter_mm)):
        keep = info["diameter"] <= cut
        ok = base["held_end"]
        section: dict[str, Any] = {
            "held": _rate(ok, keep),
            "by_pool": {p: _rate(ok, keep & (info["kind"] == p)) for p in POOLS},
            "by_diameter": _bins(info["diameter"], DIAMETER_BINS_MM, ok, keep),
            "by_height": _bins(info["height"], HEIGHT_BINS_MM, ok, keep),
            "by_mass": _bins(info["mass"], MASS_BINS_G, ok, keep),
            "by_planned_depth": _bins(info["planned"], (0, 10.5, 20.5, 40), ok, keep),
            "by_angle": {f"{a:g}": _rate(ok, keep & (info["psi"] == a)) for a in np.unique(info["psi"])},
        }
        depth = slope * axis_offset(base["first"])[:, 2] + intercept
        grasped = keep & ~np.isnan(base["first"][:, 0])
        for kind in ("attack", "at_object"):
            m = grasped & (info["kind"] == kind)
            if m.sum() < 2:  # (a correlation needs two)
                continue
            d, p = depth[m], info["planned"][m]
            section[f"{kind}_depth"] = {
                "n": int(m.sum()),
                "planned_median_mm": float(np.median(p)),
                "grasped_median_mm": float(np.median(d)),
                "shift_median_mm": float(np.median(d - p)),
                "correlation": float(np.corrcoef(p, d)[0, 1]),
                "shallow_share": float((d < 8).mean()),
                "deep_share": float((d >= 16).mean()),
                "held_by_grasped_depth": _bins(depth, DEPTH_BINS_MM, ok, m),
            }
        pushes: dict[str, Any] = {}
        for w, ep in sorted(episodes.items()):
            inf = of(ep["rows"])
            kp = inf["diameter"] <= cut
            dp = slope * axis_offset(ep["first"])[:, 2] + intercept
            g = kp & ~np.isnan(ep["first"][:, 0])
            pushes[f"{w:g}"] = {
                "held": _rate(ep["held_end"], kp),
                "by_diameter": _bins(inf["diameter"], DIAMETER_BINS_MM, ep["held_end"], kp),
                "by_grasped_depth": _bins(dp, DEPTH_BINS_MM, ep["held_end"], g),
            }
        section["pushes"] = pushes
        out[label] = section
    return out


def print_report(r: dict[str, Any]) -> None:
    """The report, readably."""

    def row(d: dict[str, Any]) -> str:
        return "  ".join(f"{k}: {v['held']:.0%} ({v['n']})" for k, v in d.items() if v["n"])

    f = r["depth_fit"]
    print(f"depth from the pinch frame: fitted on the in-jaws starts, rms {f['rms_mm']:.1f} mm")
    for label, s in r.items():
        if label == "depth_fit":
            continue
        print(f"\n== {label}: held at the end {s['held']['held']:.1%} ({s['held']['n']})")
        for key in ("by_pool", "by_diameter", "by_height", "by_mass", "by_planned_depth", "by_angle"):
            print(f"  {key:18s} {row(s[key])}")
        for kind in ("attack", "at_object"):
            d = s.get(f"{kind}_depth")
            if d:
                print(
                    f"  {kind} grasps: planned {d['planned_median_mm']:.1f} mm, grasped {d['grasped_median_mm']:.1f} "
                    f"(shift {d['shift_median_mm']:+.1f}, corr {d['correlation']:.2f}; shallow < 8 mm "
                    f"{d['shallow_share']:.0%}, deep >= 16 mm {d['deep_share']:.0%})"
                )
                print(f"    held by the depth grasped: {row(d['held_by_grasped_depth'])}")
        print(
            "  pushes (x weight): "
            + "  ".join(f"{w}: {p['held']['held']:.0%}" for w, p in s["pushes"].items())
        )
        for w, p in s["pushes"].items():
            print(f"    {w}x by diameter: {row(p['by_diameter'])}")
            print(f"    {w}x by depth grasped: {row(p['by_grasped_depth'])}")


def main(argv: list[str] | None = None) -> None:
    """Command line entry point; see the module docstring."""
    import torch

    from . import bank
    from .start_pool import StartPool
    from .starts import bank_anchors

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("train_dir", type=Path)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--checkpoint", default="model_final.pt")
    parser.add_argument("--pool", type=Path, default=None, help="default: the run's held-out pool")
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--episode-s", type=float, default=12.0)
    parser.add_argument("--push-weights", default="0,0.25,0.5,0.75,1.0")
    parser.add_argument("--max-diameter-mm", type=float, default=50.0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    settings = json.loads((args.train_dir / "settings.json").read_text())
    pool_path = args.pool or Path(settings.get("eval_pool") or settings["pool"])
    pool = StartPool.load(pool_path)
    _, lines = bank.load(args.bank)
    anchors = bank_anchors(lines, None if pool.placements is None else {int(p) for p in pool.placements})
    weights = sorted({0.0, *(float(w) for w in args.push_weights.split(","))})
    episodes = {}
    for w in weights:
        episodes[w] = run_episodes(
            args.train_dir, args.checkpoint, args.worlds, args.episode_s, w, args.device
        )
        print(f"push {w:g} x weight: held at the end {episodes[w]['held_end'].mean():.1%}", flush=True)
    r = report(episodes, pool, anchors, args.max_diameter_mm)
    r["settings"] = {
        "train_dir": str(args.train_dir), "checkpoint": args.checkpoint, "worlds": args.worlds,
        "episode_s": args.episode_s, "pool": str(pool_path),
    }  # fmt: skip
    print_report({k: v for k, v in r.items() if k != "settings"})
    if args.out is not None:
        args.out.write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
