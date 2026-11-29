"""A dataset for the vision probe: a teacher's rollouts seen by the wrist camera, each frame with the object's pose.

  python -m lerobot.felix_jr.sim2real.probe_data <a run's train/ folder> --pool <start pool .npz> --out <dir>
      [--checkpoint model_699.pt] [--worlds 1024] [--rounds 3] [--every 6] [--noise 0.3] [--size 224 168]
      [--appearance]

The teacher (a run's policy, its environment as `settings.json` has it) plays from the pool's starts, every pool equally
likely, `--rounds` times `--steps` policy steps (default an episode's length; worlds that end are reset and go on), its
actions given Gaussian noise of a per-world scale drawn from [0, `--noise`] each round (to see states the teacher
itself avoids). Every `--every`-th step, each world's wrist frame (`render_bench.camera_cfg`, RGB) and its labels:

- `in_pinch` (N, 6), `in_root` (N, 6): the object's center and axis in the pinch frame and the root frame, live and
  without noise (`MjlabCylinder.in_pinch`, `in_root`: the actor's `object_in_pinch`, `object_in_root`);
- `size` (N, 2): its radius and height (true);
- `pinch_pos` (N, 3), `pinch_quat` (N, 4, w x y z): the gripper's pinch frame in the root frame (what the robot knows
  from its joints: a base-frame estimate put in each frame's pinch frame, `head_prior`);
- `visible` (N,): the share of the frame that is the object (the camera's segmentation);
- `held` (N,): held as the reward counts it; `pool` (N,): the start's pool (an index into `pools`); `row` (N,): the
  start's row in the pool file; `step` (N,): the step in the episode; `world`, `round` (N,).

Writes `<out>/frames.npy` (N, H, W, 3) uint8 (a memory map: ~110 kB a frame at 224 x 168) and `<out>/labels.npz`
(with `pools`, the settings and the checkpoint). Split by placement through the pool files (record the run's training
pool and its held-out pool into two folders).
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
from .pool_reset import pool_reset
from .probe_loop import term_slices
from .render_bench import SENSOR, camera_cfg
from .start_pool import POOLS
from .videos import make_video_env

MJ_OBJ_GEOM = 5  # (mujoco.mjtObj.mjOBJ_GEOM: the segmentation's object type for geoms)


def policy_std(policy: Any) -> list[float] | None:
    """The teacher's action spread (std per action) from its distribution module (rsl_rl's), None if it has none."""
    import torch

    dist = getattr(policy, "distribution", None)
    if dist is None:
        return None
    lo, hi = dist.std_range
    if hasattr(dist, "std_param"):
        std = dist.std_param.clamp(lo, hi)
    elif hasattr(dist, "log_std_param"):
        std = torch.exp(dist.log_std_param.clamp(*dist.log_std_range))
    else:
        return None
    return [float(v) for v in std.detach().cpu()]


def object_share(env: Any, cyl: obj.MjlabCylinder) -> torch.Tensor:
    """Each world's share of the wrist frame that is the object (its geoms in the camera's segmentation)."""
    seg = env.scene.sensors[SENSOR].data.segmentation  # (N, H, W, 2): ids, types
    ids = env.scene[cyl.entity].indexing.geom_ids.to(seg.device)
    hit = torch.isin(seg[..., 0], ids) & (seg[..., 1] == MJ_OBJ_GEOM)
    return hit.flatten(1).float().mean(dim=1)


def record(
    train_dir: Path,
    pool: Path,
    out: Path,
    checkpoint: str | None = None,
    worlds: int = 1024,
    rounds: int = 3,
    steps: int | None = None,
    every: int = 6,
    noise: float = 0.3,
    size: tuple[int, int] = (224, 168),
    device: str = "cuda:0",
    seed: int = 0,
    appearance: bool = False,
    view_noise: dict[str, Any] | None = None,
    shadows: bool = False,
    jaw_holders: bool = False,
) -> dict[str, Any]:
    """The dataset (the module docstring) written into `out`; returns its summary."""
    from mjlab.rl import MjlabOnPolicyRunner

    from . import robot
    from .train import runner_cfg

    torch.manual_seed(seed)
    robot.DRAW_JAW_HOLDERS = jaw_holders  # (before the scene is built)
    settings = json.loads((train_dir / "settings.json").read_text())
    sensor = camera_cfg(*size, data_types=("rgb", "segmentation"), shadows=shadows)
    env, wrapped = make_video_env(
        settings,
        worlds,
        device,
        pool,
        sensors=(sensor,),
        appearance=appearance,
        view_noise=view_noise,
    )
    runner = MjlabOnPolicyRunner(wrapped, asdict(runner_cfg(1, 0, "tensorboard", 1, 24)), None, device)
    ckpt = train_dir / (checkpoint or "model_final.pt")
    runner.load(str(ckpt), map_location=device)
    policy = runner.get_inference_policy(device=device)
    cyl, term = obj.of(env), pool_reset(env)
    assert term is not None
    steps = steps or int(env.max_episode_length)
    per_round = len(range(0, steps, every))
    total = rounds * per_round * worlds
    out.mkdir(parents=True, exist_ok=True)
    frames = np.lib.format.open_memmap(
        out / "frames.npy", mode="w+", dtype=np.uint8, shape=(total, size[1], size[0], 3)
    )
    labels: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "in_pinch",
            "in_root",
            "size",
            "pinch_pos",
            "pinch_quat",
            "visible",
            "moved",
            "tilt",
            "held",
            "pool",
            "row",
            "step",
            "world",
            "round",
            "episode",
            "action",
            "obs",
        )
    }
    pool_index = {p: i for i, p in enumerate(POOLS)}
    started, at = time.perf_counter(), 0
    world = np.arange(worlds)
    episode = torch.zeros(worlds, dtype=torch.long, device=device)
    with torch.inference_mode():
        for r in range(rounds):
            scale = noise * torch.rand(worlds, 1, device=device)
            obs, _ = wrapped.reset()
            action = policy(obs)
            for k in range(steps):
                obs, _, dones, _ = wrapped.step(action + scale * torch.randn_like(action))
                episode += dones.to(
                    torch.long
                )  # (a world that ended starts its next episode: runs split there)
                # the teacher's action at the state the frame shows (its mean: the inference policy's), executed next
                action = policy(obs)
                if k % every:
                    continue
                frames[at : at + worlds] = env.scene.sensors[SENSOR].data.rgb.cpu().numpy()
                at += worlds
                # (copies: on the CPU device `.cpu().numpy()` is a view, and these buffers change in place)
                rows = term.rows.cpu().numpy().copy()
                labels["in_pinch"].append(cyl.in_pinch(env).cpu().numpy())
                pos, quat = task.pinch_pose(env)
                labels["pinch_pos"].append(pos.cpu().numpy().copy())
                labels["pinch_quat"].append(quat.cpu().numpy().copy())
                in_root = cyl.in_root(env)
                labels["in_root"].append(in_root.cpu().numpy())
                # (the frame's flags, for filtering after: the object's move since its start, and its tilt)
                start = term.qpos[term.rows][:, term.object_q].to(in_root.dtype)
                labels["moved"].append((in_root[:, :3] - start).norm(dim=1).cpu().numpy())
                up = in_root[:, 5].abs().clamp(max=1.0)
                labels["tilt"].append(torch.rad2deg(torch.arccos(up)).cpu().numpy())
                labels["size"].append(cyl.size(env).cpu().numpy())
                labels["visible"].append(object_share(env, cyl).cpu().numpy())
                labels["held"].append((task.held(env, cyl) > 0).cpu().numpy())
                labels["pool"].append(np.array([pool_index[str(p)] for p in term.pool.pool[rows]]))
                labels["row"].append(rows)
                labels["step"].append(env.episode_length_buf.cpu().numpy().copy())
                labels["world"].append(world)
                labels["round"].append(np.full(worlds, r))
                labels["episode"].append(episode.cpu().numpy().copy())
                labels["action"].append(action.float().cpu().numpy().copy())
                labels["obs"].append(obs["actor"].float().cpu().numpy().copy())
            print(f"round {r + 1}/{rounds}: {at} frames ({time.perf_counter() - started:.0f} s)", flush=True)
    frames.flush()
    arrays = {k: np.concatenate(v) for k, v in labels.items()}
    summary = {
        "frames": at,
        "size": list(size),
        "train_dir": str(train_dir),
        "checkpoint": ckpt.name,
        "pool": str(pool),
        "noise": noise,
        "appearance": appearance,
        "view_noise": view_noise,
        # the actor's observation's columns by term (`obs`; the student replaces the object's with its estimate), the
        # teacher's action spread (its Gaussian's std: a loss weighting each action by it is the KL's)
        "actor_terms": {name: [sl.start, sl.stop] for name, sl in term_slices(env).items()},
        "action_std": policy_std(policy),
        "shadows": shadows,
        "jaw_holders": jaw_holders,
        "every": every,
        "seconds": time.perf_counter() - started,
        "visible_share": float((arrays["visible"] > 0).mean()),
        "held_share": float(arrays["held"].mean()),
    }
    np.savez(out / "labels.npz", **arrays, pools=np.array(POOLS), summary=json.dumps(summary))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    env.close()
    return summary


def main(argv: list[str] | None = None) -> None:
    """The command line (the module docstring)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("train_dir", type=Path)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", default=None, help="default: model_final.pt")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--steps", type=int, default=None, help="policy steps a round (default: an episode's)"
    )
    parser.add_argument("--every", type=int, default=6)
    parser.add_argument("--noise", type=float, default=0.3)
    parser.add_argument("--size", type=int, nargs=2, default=[224, 168], metavar=("W", "H"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--appearance", action="store_true", help="the look randomized (`appearance`)")
    parser.add_argument("--shadows", action="store_true", help="the lights cast shadows in the frames")
    parser.add_argument(
        "--jaw-holders",
        action="store_true",
        help="the jaws' ends that hold the fingers drawn (off by default: they hurt the probe on real frames)",
    )
    parser.add_argument(
        "--view-mean",
        type=float,
        nargs=3,
        default=None,
        metavar=("ALONG", "ACROSS", "UP"),
        help="the attack starts' gripper moved at each reset (m; `mjlab_env.ViewNoise`): the offset's mean",
    )
    parser.add_argument(
        "--view-std", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("ALONG", "ACROSS", "UP")
    )
    parser.add_argument(
        "--joint-noise-deg",
        type=float,
        nargs="+",
        default=(0.0,),
        help="with --view-mean: the joints' own spread (one, or one a joint: pan, lift, elbow, wrist flex, roll)",
    )
    args = parser.parse_args(argv)
    summary = record(
        args.train_dir,
        args.pool,
        args.out,
        args.checkpoint,
        args.worlds,
        args.rounds,
        args.steps,
        args.every,
        args.noise,
        tuple(args.size),
        args.device,
        args.seed,
        args.appearance,
        None
        if args.view_mean is None
        else {
            "mean_m": tuple(args.view_mean),
            "std_m": tuple(args.view_std),
            "joint_std_deg": tuple(args.joint_noise_deg),
        },
        args.shadows,
        args.jaw_holders,
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
