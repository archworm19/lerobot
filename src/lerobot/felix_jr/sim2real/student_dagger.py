"""D2, DAgger for the cylinder-slot student: it drives, the teacher labels every step, it learns online.

`docs/student_distillation.md` (D2). The student is `student_train`'s (the teacher's actor, its 14 object inputs the
probe's estimate, filtered: `probe_loop`'s `probe_mean`), started from a D1 student (`--student`) or from the teacher's
weights. Each iteration, every training world plays an episode's length of steps (worlds that end are reset and go on):

- the wrist frame through the probe (`probe_loop.Probe`; a prior head starts from the head camera's simulated fit,
  carried with the jaws while held), the running mean, put in the actor's object columns: the student's inputs;
- the teacher's label from the same step's own observation (the truth, with its observation noise): its Gaussian's
  mean (`student_train.load_teacher`);
- who drives is drawn once an episode: the teacher with probability beta (`--beta`, falling linearly to 0 over
  `--beta-iterations`), else the student; the action executed with Gaussian noise of a per-world scale drawn from
  [0, `--noise`] each iteration (as `probe_data`'s);
- every (student input, teacher label) kept (DAgger's aggregate: 42 + 6 numbers a step), the student trained
  `--epochs` passes over all of it (the squared error weighted by 1/std^2, as `student_train`).

Every `--eval-every` iterations (and before the first) the student alone in the held-out pool's worlds
(`probe_loop.run`: held at the end, by start pool). Writes `<out>/student.pt` (`student_train`'s format: `probe_loop
--student` reads it) at each evaluation, the best by held at the end as `best.pt`, and `metrics.json`.

  python -m lerobot.felix_jr.sim2real.student_dagger <teacher run's train/> --checkpoint model_600.pt
      --pool <train pool .npz> --test-pool <held-out pool .npz> --out <dir>
      [--student <D1 student.pt> | --heads <heads.pt> --head iter3_separate] [--worlds 1024] [--test-worlds 1024]
      [--iterations 20] [--beta 0.5] [--beta-iterations 4] [--epochs 2] [--noise 0.3] [--appearance]
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from .probe_loop import Inputs, Probe, _student_policy, run, term_slices
from .render_bench import camera_cfg
from .start_pool import POOLS
from .student_train import Actor, load_student, load_teacher
from .videos import make_video_env

MIN_STD = 0.05  # (the teacher's action spread floored: the loss's weights 1/std^2 bounded)


def teacher_std(path: Path) -> list[float]:
    """The teacher's action spread (std per action) from its rsl_rl checkpoint (`std_param` or `log_std_param`)."""
    saved = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    if "distribution.std_param" in saved:
        std = saved["distribution.std_param"]
    elif "distribution.log_std_param" in saved:
        std = torch.exp(saved["distribution.log_std_param"])
    else:
        raise ValueError(f"{path}: no action spread in the actor")
    return [max(float(s), MIN_STD) for s in std.reshape(-1)]


def beta_at(iteration: int, beta: float, iterations: int) -> float:
    """The teacher's share of episodes at an iteration (from 0): `beta` falling linearly to 0 over `iterations`."""
    if iterations <= 0:
        return 0.0
    return beta * max(0.0, 1.0 - iteration / iterations)


def replace_columns(
    actor: torch.Tensor, new: dict[str, torch.Tensor] | None, cols: dict[str, slice]
) -> torch.Tensor:
    """The actor's observation (N, D) with the terms in `new` written into their columns (a copy)."""
    out = actor.clone()
    for name, value in (new or {}).items():
        if name in cols:
            out[:, cols[name]] = value
    return out


def collect(
    env: Any,
    wrapped: Any,
    teacher: Actor,
    student: Actor,
    inputs: Inputs,
    beta: float,
    noise: float,
    steps: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """An iteration's steps in every world from fresh resets: (student inputs (S*N, D), teacher labels (S*N, A), stats)."""
    cols = term_slices(env)
    n, dev = env.num_envs, env.device
    xs, ys = [], []
    student.eval()
    with torch.no_grad():  # (not inference mode: the tensors kept are trained on)
        obs, _ = wrapped.reset()
        fresh = torch.ones(n, dtype=torch.bool, device=dev)
        teacher_drives = torch.rand(n, device=dev) < beta
        scale = noise * torch.rand(n, 1, device=dev)
        driven = torch.zeros((), device=dev)
        for _ in range(steps):
            new = inputs(fresh)
            actor = obs["actor"].float()
            x = replace_columns(actor, new, cols)
            label = teacher(actor)
            act = torch.where(teacher_drives[:, None], label, student(x))
            xs.append(x)
            ys.append(label)
            driven = driven + (~teacher_drives).float().mean()
            obs, _, dones, _ = wrapped.step(act + scale * torch.randn_like(act))
            fresh = dones.bool()
            # (a world starting its next episode draws who drives it again)
            teacher_drives = torch.where(fresh, torch.rand(n, device=dev) < beta, teacher_drives)
    stats = {"student_share": float(driven) / steps}
    return torch.cat(xs), torch.cat(ys), stats


def fit(
    student: Actor,
    optim: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
    epochs: int,
    batch: int,
) -> float:
    """`epochs` passes over (x, y), the squared error weighted by `w`; returns the last pass's mean loss."""
    student.train()
    last = 0.0
    for _ in range(epochs):
        order = torch.randperm(len(x), device=x.device)
        total, count = 0.0, 0
        for start in range(0, len(x), batch):
            b = order[start : start + batch]
            loss = ((student(x[b]) - y[b]) ** 2 * w).sum(dim=1).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
            total, count = total + float(loss.detach()) * len(b), count + len(b)
        last = total / max(count, 1)
    student.eval()
    return last


def evaluate(
    env: Any, wrapped: Any, student: Actor, probe: Any, noise_m: float, seed: int, steps: int | None
) -> dict:
    """The student alone in `env`'s worlds, an episode each (`probe_loop.run` under `probe_mean`)."""
    student.eval()
    return run(env, wrapped, _student_policy(student), Inputs("probe_mean", env, probe, noise_m), seed, steps)


def dagger(
    env: Any,
    wrapped: Any,
    test: tuple[Any, Any] | None,
    teacher: Actor,
    student: Actor,
    probe: Any,
    std: list[float],
    out: Path,
    info: dict[str, Any],
    iterations: int = 20,
    beta: float = 0.5,
    beta_iterations: int = 4,
    epochs: int = 2,
    batch: int = 4096,
    lr: float = 1e-4,
    noise: float = 0.3,
    noise_m: float = 0.001,
    steps: int | None = None,
    eval_every: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    """The DAgger loop (the module docstring); returns the metrics (also in `out/metrics.json`)."""
    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    dev = env.device
    steps = steps or int(env.max_episode_length)
    teacher, student = teacher.to(dev).eval(), student.to(dev)
    w = torch.tensor(std, device=dev) ** -2
    optim = torch.optim.AdamW(student.mlp.parameters(), lr=lr, weight_decay=1e-4)
    inputs = Inputs(
        "probe_mean", env, probe, noise_m
    )  # (its filter's state carried across iterations' resets)
    buffer_x: list[torch.Tensor] = []
    buffer_y: list[torch.Tensor] = []
    history: list[dict[str, Any]] = []
    best = -1.0
    info = dict(info, filter="mean", actor_terms={k: [s.start, s.stop] for k, s in term_slices(env).items()})

    def save(name: str) -> None:
        torch.save(dict(info, actor=student.state_dict()), out / name)

    def score(row: dict[str, Any], iteration: int) -> None:
        nonlocal best
        if test is None or (iteration % eval_every and iteration != iterations):
            return
        r = evaluate(*test, student, probe, noise_m, seed + 1000, steps)
        row["held_at_end"] = r["all"]["held_at_end"]
        row["held_ever"] = r["all"]["held_ever"]
        row["by_pool"] = {p: r[p]["held_at_end"] for p in POOLS if p in r}
        row["ended"] = r["ended"]
        row["lost_why"] = r.get("lost_why")
        save("student.pt")
        if row["held_at_end"] > best:
            best = row["held_at_end"]
            save("best.pt")

    started = time.perf_counter()
    row: dict[str, Any] = {"iteration": 0}
    score(row, 0)
    history.append(row)
    print(f"iteration 0 (the start): {row}", flush=True)
    for it in range(1, iterations + 1):
        b = beta_at(it - 1, beta, beta_iterations)
        x, y, stats = collect(env, wrapped, teacher, student, inputs, b, noise, steps)
        buffer_x.append(x)
        buffer_y.append(y)
        ax, ay = torch.cat(buffer_x), torch.cat(buffer_y)
        with torch.no_grad():  # (the new states, before training on them)
            before = float(((student(x) - y) ** 2 * w).sum(dim=1).mean())
        loss = fit(student, optim, ax, ay, w, epochs, batch)
        row = {
            "iteration": it,
            "beta": b,
            **stats,
            "new_states_loss": before,
            "loss": loss,
            "samples": len(ax),
            "seconds": time.perf_counter() - started,
        }
        score(row, it)
        history.append(row)
        print(f"iteration {it}/{iterations}: {json.dumps(row)}", flush=True)
        (out / "metrics.json").write_text(
            json.dumps({"history": history, "info": info}, indent=1, default=str)
        )
    if test is None:
        save("student.pt")
    metrics = {"history": history, "info": info, "best_held_at_end": best}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    return metrics


def main(argv: list[str] | None = None) -> None:
    """The command line (the module docstring)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("train_dir", type=Path)
    parser.add_argument("--checkpoint", default="model_final.pt")
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--test-pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--student", type=Path, default=None, help="a D1 student.pt to start from (default: the teacher)"
    )
    parser.add_argument("--heads", type=Path, default=None, help="the probe (default: the student's)")
    parser.add_argument("--head", default=None)
    parser.add_argument("--hub", type=Path, default=None)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--test-worlds", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--beta-iterations", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--noise", type=float, default=0.3)
    parser.add_argument("--steps", type=int, default=None, help="steps an iteration (default: an episode's)")
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--size", type=int, nargs=2, default=[224, 168], metavar=("W", "H"))
    parser.add_argument("--appearance", action="store_true", help="the look randomized (`appearance`)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    ckpt = args.train_dir / args.checkpoint
    teacher = load_teacher(ckpt)
    if args.student is not None:
        student, saved = load_student(args.student, "cpu")
        args.heads = args.heads or Path(saved["heads"])
        args.head = args.head or saved["head"]
    else:
        student = load_teacher(ckpt)
    if args.heads is None:
        parser.error("--heads (or --student)")
    args.head = args.head or "attention"
    settings = json.loads((args.train_dir / "settings.json").read_text())
    sensors = (camera_cfg(*args.size),)
    env, wrapped = make_video_env(
        settings, args.worlds, args.device, args.pool, sensors=sensors, appearance=args.appearance
    )
    test = make_video_env(
        settings, args.test_worlds, args.device, args.test_pool, sensors=sensors, appearance=args.appearance
    )
    probe = Probe(args.heads, args.device, args.hub, args.head)
    std = teacher_std(ckpt)
    info = {
        "inputs": int(student.mean.shape[0]),
        "outputs": len(std),
        "heads": str(args.heads),
        "head": args.head,
        "teacher": str(ckpt),
        "started_from": str(args.student or ckpt),
        "settings": {k: str(v) for k, v in vars(args).items()},
    }
    metrics = dagger(
        env,
        wrapped,
        test,
        teacher,
        student,
        probe,
        std,
        args.out,
        info,
        args.iterations,
        args.beta,
        args.beta_iterations,
        args.epochs,
        args.batch,
        args.lr,
        args.noise,
        float(settings.get("object_noise_m", 0.001)),
        args.steps,
        args.eval_every,
        args.seed,
    )
    print(json.dumps({"best_held_at_end": metrics["best_held_at_end"]}))


if __name__ == "__main__":
    main()
