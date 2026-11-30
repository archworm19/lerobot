"""A checkpoint evaluated with episodes of a chosen length: the holds' test (a hold the robot keeps longer than 12 s).

  python -m lerobot.felix_jr.sim2real.hold_eval <a run's train/ folder> --checkpoint model_1499.pt
      [--episode-s 24] [--worlds 2048] [--pool <pool .npz>] [--out <file.json>]
      [--push-test [--push-weight 1.0] [--push-at-s 1.0] [--push-s 0.3]]

The run's environment (`settings.json`: its lift target and squeeze, if any; `videos.make_video_env`, every start pool
equally likely) on its held-out pool (default), the episodes `--episode-s` long; one episode in every world
(`train.evaluate`: held at the end and at some point by start pool, at the target at the end with a lift target, the
grip's load while held). `docs/rl_experiments.md` (2026-11-22): holds decayed with time (98.4 % at 6 s, 89.8 % at 24 s),
the gripper's target wandering open. `--push-test`: one push an episode in every world (`pushes.HeldPushes`' test:
`--push-weight` times the object's weight, horizontal, a random direction, `--push-s` long, `--push-at-s` of holding
after the grasp); held at the end is then the share that survived it (and `pushes`: the pushes' own count).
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
    push_test: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The checkpoint's evaluation (the module docstring)."""
    from mjlab.rl import MjlabOnPolicyRunner

    from .train import evaluate, runner_cfg
    from .videos import make_video_env

    settings = json.loads((train_dir / "settings.json").read_text())
    pushes = None if push_test is None else {"test": True, **push_test}
    env, wrapped = make_video_env(settings, worlds, device, pool, episode_s=episode_s, pushes=pushes)
    runner = MjlabOnPolicyRunner(wrapped, asdict(runner_cfg(1, 0, "tensorboard", 1, 24)), None, device)
    runner.load(str(train_dir / checkpoint), map_location=device)
    policy = runner.get_inference_policy(device=device)
    result = evaluate(env, wrapped, policy)
    if push_test is not None:
        from .pushes import HeldPushes

        term = env.event_manager.get_term_cfg("held_pushes").func
        assert isinstance(term, HeldPushes)
        result["pushes"] = {**push_test, **term.stats()}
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
    parser.add_argument("--push-test", action="store_true", help="one push an episode (the module docstring)")
    parser.add_argument(
        "--push-weight", type=float, default=1.0, help="the push, a share of the object's weight"
    )
    parser.add_argument("--push-at-s", type=float, default=1.0, help="the push this long into the hold")
    parser.add_argument("--push-s", type=float, default=0.3, help="the push's duration (s)")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    push_test = (
        {"weight_scale": (args.push_weight, args.push_weight), "at_s": args.push_at_s,
         "duration_s": (args.push_s, args.push_s)}
        if args.push_test
        else None
    )  # fmt: skip
    result = hold_eval(
        args.train_dir, args.checkpoint, args.episode_s, args.worlds, args.pool, args.device, push_test
    )
    text = json.dumps(result, indent=1)
    print(text)
    if args.out is not None:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
