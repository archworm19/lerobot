"""A checkpoint evaluated with episodes of a chosen length: the holds' test (a hold the robot keeps longer than 12 s).

  python -m lerobot.felix_jr.sim2real.hold_eval <a run's train/ folder> --checkpoint model_1499.pt
      [--episode-s 24] [--worlds 2048] [--pool <pool .npz>] [--out <file.json>]

The run's environment (`settings.json`: its lift target and squeeze, if any; `videos.make_video_env`, every start pool
equally likely) on its held-out pool (default), the episodes `--episode-s` long; one episode in every world
(`train.evaluate`: held at the end and at some point by start pool, at the target at the end with a lift target, the
grip's load while held). `docs/rl_experiments.md` (2026-11-22): holds decayed with time (98.4 % at 6 s, 89.8 % at 24 s),
the gripper's target wandering open.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch


def hold_eval(
    train_dir: Path,
    checkpoint: str,
    episode_s: float = 24.0,
    worlds: int = 2048,
    pool: Path | None = None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """The checkpoint's evaluation (the module docstring)."""
    from mjlab.rl import MjlabOnPolicyRunner

    from .train import evaluate, runner_cfg
    from .videos import make_video_env

    settings = json.loads((train_dir / "settings.json").read_text())
    env, wrapped = make_video_env(settings, worlds, device, pool, episode_s=episode_s)
    runner = MjlabOnPolicyRunner(wrapped, asdict(runner_cfg(1, 0, "tensorboard", 1, 24)), None, device)
    runner.load(str(train_dir / checkpoint), map_location=device)
    policy = runner.get_inference_policy(device=device)
    result = evaluate(env, wrapped, policy)
    env.close()
    return {"checkpoint": checkpoint, "episode_s": episode_s, **result}


def main(argv: list[str] | None = None) -> None:
    """Command line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("train_dir", type=Path)
    parser.add_argument("--checkpoint", default="model_final.pt")
    parser.add_argument("--episode-s", type=float, default=24.0)
    parser.add_argument("--worlds", type=int, default=2048)
    parser.add_argument("--pool", type=Path, default=None, help="default: the run's held-out pool")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    result = hold_eval(args.train_dir, args.checkpoint, args.episode_s, args.worlds, args.pool, args.device)
    text = json.dumps(result, indent=1)
    print(text)
    if args.out is not None:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
