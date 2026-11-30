"""The probe session's frames rendered in the training's renderer: each real view's twin, the object at its truth.

`docs/sim2real_grasp.md`, "The probe on the robot". For each spot of a `probe_session` (its frames that see the target),
the mjlab environment the probe's data was recorded in (`render_bench.camera_cfg`, MuJoCo Warp, `appearance`'s
randomized look), built with the spot's object (the cylinder, its measured size) standing at its truth (the mean of
its frames' truths, through their joints) on a table at the truth's height: each world one real frame's joints
(`mjlab_env.joint_targets`, the gripper through its map), `--looks` worlds a frame (each its own randomized look). No
step: the state written, `forward`, `sense`. Checked: the simulator's pinch frame against the real frame's (the same
calibrated model: within a fraction of a millimeter).

  python -m lerobot.felix_jr.sim2real.probe_twin probe3_cyl50_sheet [probe2_cyl50 ...] --out <dir> [--looks 8]
      [--device cuda:0]

Writes `<out>/twins.npz`: `rgb` (N, H, W, 3; `--size`, default 224 x 168: a larger head's frames resized down for the
smaller), `obs` (N, D: the actor's observation there, the robot still: an image student's own readings), and per twin
its session, spot, frame (`frames_of`'s order) and look. `probe_session --evaluate`'s heads then read it with the real frames (`twin_scores`).
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import probe_session as ps


def render_spot(
    records: list[ps.Placement],
    frames: list[ps.Frame],
    spot: int,
    looks: int,
    device: str,
    size: tuple[int, int] = (224, 168),
) -> tuple[np.ndarray, np.ndarray, float]:
    """The twins of one spot's frames (`looks` each): RGB, the actor's observation, the pinch frames' worst miss.

    RGB (n * looks, H, W, 3); the observation (n * looks, D: the robot still at the frame's joints, a student's own
    readings); the miss in m.
    """
    from lerobot.felix_jr.calibration.xle_robot_model import XleRobotModel
    from lerobot.felix_jr.harness import api
    from lerobot.felix_jr.harness.primitives import ObjectRecord

    from . import mjlab_env as me, mjlab_task as task
    from .render_bench import SENSOR, camera_cfg

    model = XleRobotModel.load(api.MODEL)
    item = records[spot].item
    mine = [f for f in frames if f.spot == spot]
    center = np.mean([f.truth.center_root for f in mine], axis=0)
    bottom = center - np.array([0.0, 0.0, item.height / 2])
    body = ObjectRecord.upright("cylinder", {"radius": item.diameter / 2, "height": item.height}, 0.1, bottom)
    cfg = me.env_cfg(
        model,
        body=body,
        table_z=float(bottom[2]),
        num_envs=len(mine) * looks,
        object_sigma_m=0.0,
        randomize=False,
        appearance=True,
    )
    cfg.scene.sensors = (*cfg.scene.sensors, camera_cfg(size[0], size[1], ("rgb",)))
    env = me.make_env(cfg, device=device)
    env.reset()
    m, qpos = env.sim.mj_model, env.sim.data.qpos
    for i, f in enumerate(mine):
        for joint, angle in me.joint_targets(model, "right", f.view.arm_pose).items():
            adr = int(m.joint(f"robot/{joint}").qposadr[0])
            qpos[i * looks : (i + 1) * looks, adr] = angle
    env.sim.forward()
    env.scene.update(0.0)
    env.sim.sense()
    rgb = env.scene.sensors[SENSOR].data.rgb.cpu().numpy().copy()
    # (update_history: else the observation cached at the reset, not this pose's)
    obs = env.observation_manager.compute(update_history=True)["actor"].float().cpu().numpy().copy()
    pos, _ = task.pinch_pose(env)
    real = np.repeat(np.array([f.view.root_from_pinch[:3, 3] for f in mine]), looks, axis=0)
    miss = float(np.abs(pos.cpu().numpy() - real).max())
    env.close()
    return rgb, obs, miss


def render(names: list[str], looks: int, device: str, size: tuple[int, int] = (224, 168)) -> dict[str, Any]:
    """Every session's twins (the module docstring)."""
    out: dict[str, list[Any]] = {"rgb": [], "obs": [], "session": [], "spot": [], "frame": [], "look": []}
    misses = []
    for name in names:
        records = ps.load(name)
        frames, _ = ps.frames_of(records)
        for spot in sorted({f.spot for f in frames}):
            rgb, obs, miss = render_spot(records, frames, spot, looks, device, size)
            index = [k for k, f in enumerate(frames) if f.spot == spot]
            out["rgb"].append(rgb)
            out["obs"].append(obs)
            out["session"] += [name] * len(rgb)
            out["spot"] += [spot] * len(rgb)
            out["frame"] += [k for k in index for _ in range(looks)]
            out["look"] += list(range(looks)) * len(index)
            misses.append(miss)
            print(
                f"{name} spot {spot}: {len(index)} frames x {looks} looks; the pinch frames within {1000 * miss:.2f} mm"
            )
    return {
        "rgb": np.concatenate(out["rgb"]),
        "obs": np.concatenate(out["obs"]),
        **{k: np.array(v) for k, v in out.items() if k not in ("rgb", "obs")},
        "pinch_miss_m": np.array(misses),
    }


def main(argv: list[str] | None = None) -> None:
    """Command line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--looks", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, nargs=2, default=[224, 168], metavar=("W", "H"))
    args = parser.parse_args(argv)
    twins = render(args.names, args.looks, args.device, tuple(args.size))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "twins.npz", **twins, names=np.array(args.names))
    (args.out / "summary.json").write_text(
        json.dumps(
            {"twins": len(twins["rgb"]), "pinch_miss_mm": (1000 * twins["pinch_miss_m"]).tolist()}, indent=1
        )
    )
    print(f"wrote {args.out / 'twins.npz'}: {len(twins['rgb'])} twins")


if __name__ == "__main__":
    main()
