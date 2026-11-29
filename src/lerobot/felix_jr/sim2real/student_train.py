"""The cylinder-slot student: the teacher's actor, its object inputs the vision probe's estimate, cloned from the teacher.

`docs/student_distillation.md` (D1, the first student). The teacher's actor reads 42 numbers, 14 of them the object as
only the simulator knows it (`object_in_root`, `object_in_pinch`: centre and axis; `object_size`: radius and height).
The student is the same network, started from the teacher's weights, those 14 filled from the probe instead: the
wrist frame through the frozen DINOv2-S and a head (`probe_train`; a prior head from the head camera's simulated fit,
`head_prior`), optionally filtered across a run's frames (the running mean in the base frame while the object stands,
reset when it is grasped: `docs/sim2real_grasp.md`, "Across frames"), put back in each frame's pinch and base frames
through the gripper's pose. It learns the teacher's action at each frame (`probe_data`: the Gaussian's mean), the
squared error weighted per action by 1/std^2 (the KL between Gaussians of the teacher's spread).

  python -m lerobot.felix_jr.sim2real.student_train --train <probe_data dir> --test <probe_data dir>
      --teacher <run>/train/model_600.pt --heads <heads.pt> [--head iter3_separate] [--filter mean] --out <dir>

The probe runs once over every frame (the estimates cached in `<out>`); then the training needs no images. Reported
each epoch on the test frames: the weighted error of the student, of the teacher given the same estimates (the start:
what the closed-loop test's "probe" condition drove with), and of the teacher given its own inputs (the floor: 0 but
for its observation noise). Writes `<out>/student.pt` (the actor, its inputs' layout, the probe used) and `metrics.json`.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

OBJECT_TERMS = ("object_in_root", "object_in_pinch", "object_size")
HIDDEN = (512, 256, 128)  # the teacher's actor (`train.runner_cfg`)
NORM_EPS = 1e-2  # rsl_rl's `EmpiricalNormalization`


class Actor(nn.Module):
    """The teacher's actor as a plain module: its observation normalizer (fixed) and its MLP (ELU); the action's mean."""

    def __init__(self, inputs: int, outputs: int, hidden: tuple[int, ...] = HIDDEN) -> None:
        """The layers, the normalizer at identity until loaded."""
        super().__init__()
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("std", torch.ones(inputs))
        layers: list[nn.Module] = []
        width = inputs
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ELU()]
            width = h
        layers.append(nn.Linear(width, outputs))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The action (B, outputs) of observations (B, inputs)."""
        return self.mlp((x - self.mean) / (self.std + NORM_EPS))


def load_teacher(path: Path) -> Actor:
    """The teacher's actor from an rsl_rl checkpoint (`model_*.pt`): its normalizer's statistics and its MLP."""
    saved = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    weights = [k for k in saved if k.startswith("mlp.") and k.endswith(".weight")]
    actor = Actor(saved[weights[0]].shape[1], saved[weights[-1]].shape[0])
    actor.mean.copy_(saved["obs_normalizer._mean"].reshape(-1))
    actor.std.copy_(saved["obs_normalizer._std"].reshape(-1))
    actor.mlp.load_state_dict({k.removeprefix("mlp."): v for k, v in saved.items() if k.startswith("mlp.")})
    return actor


def probe_estimates(
    folder: Path, heads: Path, head: str | None, device: str, batch: int = 256, seed: int = 0
) -> tuple[np.ndarray, str]:
    """The probe's estimate on every frame of a `probe_data` folder: (N, 8: centre, axis, radius, height; pinch frame).

    A prior head starts from the head camera's simulated fit (`head_prior`, one error an episode, `seed`'s draw), carried
    with the jaws while the object is held (`carried_priors`: as `probe_loop` gives it).
    Returns the estimates and the head's name.
    """
    from .head_prior import priors
    from .probe_train import (
        PRIOR_KINDS,
        ProbeData,
        decode,
        dinov2_small,
        features,
        load_heads,
        resized,
        run_head,
        standardize,
    )

    loaded, specs, scale = load_heads(heads, device)
    name = head or next(iter(n for n, s in specs.items() if s.kind in PRIOR_KINDS), next(iter(specs)))
    net, spec = loaded[name], specs[name]
    data = ProbeData(folder)
    dino = dinov2_small(device)
    uses_prior = spec.kind in PRIOR_KINDS
    table = data.prior_table(seed) if uses_prior else None
    mean_size = data.targets()[data.visible][:, 6:8].mean(axis=0)
    all_priors = None
    if table is not None:
        root, pinch = priors(data.labels, np.arange(data.n), table, mean_size)
        all_priors = carried_priors(root, pinch, data.labels)
    out = np.zeros((data.n, 8), np.float32)
    with torch.no_grad():
        for start in range(0, data.n, batch):
            idx = np.arange(start, min(start + batch, data.n))
            rgb = resized(torch.from_numpy(np.ascontiguousarray(data.frames[idx])).to(device), spec.size)
            feats = features(dino, rgb, spec.blocks)
            prior = prior_z = None
            if all_priors is not None:
                prior = torch.from_numpy(all_priors[idx].astype(np.float32)).to(device)
                prior_z = standardize(prior, scale)
            d = decode(run_head(net, spec, feats, prior_z, prior), scale)
            out[idx] = torch.cat([d["center"], d["axis"], d["size"]], dim=1).float().cpu().numpy()
    return out, name


def runs(labels: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Each run of consecutive frames (a world's episode in a round), its indices in step order."""
    key = np.stack([labels["round"], labels["world"], labels["episode"]], axis=1)
    _, which = np.unique(key, axis=0, return_inverse=True)
    out = []
    for k in range(which.max() + 1):
        idx = np.flatnonzero(which == k)
        out.append(idx[np.argsort(labels["step"][idx], kind="stable")])
    return out


def carried_priors(root: np.ndarray, pinch: np.ndarray, labels: dict[str, np.ndarray]) -> np.ndarray:
    """The head camera's fit as the robot has it, in each frame's pinch frame (N, 8).

    `head_prior.priors` follows the object (the truth plus the episode's error): lifted, the head's one fit would not.
    Here a run's fit is the episode's draw in the base frame while the object stands, and from a grasp on it moves with
    the jaws (kept in the pinch frame of the run's first held frame); let go, it stays where it was, in the base frame.
    """
    out = pinch.copy()
    held = labels["held"].astype(bool)
    pos, quat = labels["pinch_pos"], labels["pinch_quat"]
    for idx in runs(labels):
        here = root[idx[0]].copy()  # (the fit in the base frame, while standing)
        jaws: np.ndarray | None = None  # (in the jaws' frame, while held)
        last = idx[0]  # (the last held frame: where the jaws let go)
        for i in idx:
            if held[i]:
                if jaws is None:
                    jaws = to_pinch_one(here, pos[i], quat[i])
                out[i], last = jaws, i
            else:
                if jaws is not None:
                    here = to_root(jaws[None], pos[last : last + 1], quat[last : last + 1])[0]
                    jaws = None
                out[i] = to_pinch_one(here, pos[i], quat[i])
    return out


def to_pinch_one(root: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """One cylinder (8,) from the base frame into the pinch frame at `pos`, `quat`."""
    from .head_prior import to_pinch

    return to_pinch(root[None], pos[None], quat[None])[0]


def to_root(pinch: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Cylinders (N, 8) from each frame's pinch frame to the base frame (the gripper at `pos`, `quat` w x y z)."""
    from .head_prior import quat_to_matrix

    r = quat_to_matrix(quat)
    centre = np.einsum("nij,nj->ni", r, pinch[:, :3]) + pos
    axis = np.einsum("nij,nj->ni", r, pinch[:, 3:6])
    return np.concatenate([centre, axis, pinch[:, 6:8]], axis=1)


def filtered(est: np.ndarray, labels: dict[str, np.ndarray]) -> np.ndarray:
    """The estimates averaged over each run's frames so far, in the base frame, while the object stands.

    Reset when it is grasped (then each frame's own); back in each frame's pinch frame.
    """
    from .head_prior import to_pinch

    root = to_root(est, labels["pinch_pos"], labels["pinch_quat"])
    held = labels["held"].astype(bool)
    out = root.copy()
    for idx in runs(labels):
        total, count = np.zeros(8), 0
        for i in idx:
            if held[i]:  # (in the jaws the object moves with them: no average; one starts again after)
                total, count = np.zeros(8), 0
                continue
            total, count = total + root[i], count + 1
            out[i] = total / count
            out[i, 3:6] /= max(np.linalg.norm(out[i, 3:6]), 1e-9)
    return to_pinch(out, labels["pinch_pos"], labels["pinch_quat"])


def student_inputs(
    obs: np.ndarray, est: np.ndarray, labels: dict[str, np.ndarray], terms: dict[str, list[int]]
) -> np.ndarray:
    """The actor's observations with the object's columns the estimate's (pinch and base frames, the size)."""
    x = obs.copy()
    root = to_root(est, labels["pinch_pos"], labels["pinch_quat"])
    values = {"object_in_pinch": est[:, :6], "object_in_root": root[:, :6], "object_size": est[:, 6:8]}
    for name, value in values.items():
        if name in terms:
            a, b = terms[name]
            x[:, a:b] = value
    return x


def weighted_error(
    actor: nn.Module, x: torch.Tensor, target: torch.Tensor, w: torch.Tensor, batch: int = 8192
) -> float:
    """The mean over frames of the squared error summed over actions, each weighted by `w` (1/std^2)."""
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(x), batch):
            d = actor(x[start : start + batch]) - target[start : start + batch]
            total += float((d**2 * w).sum())
    return total / len(x)


def prepare(
    folder: Path, heads: Path, head: str | None, filter_kind: str, device: str, out: Path, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], str]:
    """A folder's (student inputs, teacher inputs, teacher actions, summary, head): the estimates cached in `out`."""
    labels = dict(np.load(folder / "labels.npz"))
    summary = json.loads((folder / "summary.json").read_text())
    if "action" not in labels:
        raise ValueError(f"{folder}: recorded without the teacher's actions (`probe_data` since 2026-11-28)")
    cache = out / f"estimates_{folder.name}.npz"
    if cache.is_file():
        z = np.load(cache)
        est, name = z["est"], str(z["head"])
    else:
        est, name = probe_estimates(folder, heads, head, device, seed=seed)
        np.savez(cache, est=est, head=np.array(name))
    if filter_kind == "mean":
        est = filtered(est, labels)
    x = student_inputs(labels["obs"], est, labels, summary["actor_terms"])
    return x, labels["obs"], labels["action"], summary, name


def train(args: argparse.Namespace) -> dict[str, Any]:
    """The student trained (the module docstring); returns the metrics."""
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    x, _, y, summary, head = prepare(
        args.train, args.heads, args.head, args.filter, args.device, args.out, args.seed
    )
    xt, ot, yt, _, _ = prepare(
        args.test, args.heads, args.head, args.filter, args.device, args.out, args.seed + 1
    )
    dev = args.device
    std = summary.get("action_std") or [1.0] * y.shape[1]
    w = torch.tensor([1.0 / s**2 for s in std], device=dev)
    teacher = load_teacher(args.teacher).to(dev).eval()
    student = load_teacher(args.teacher).to(dev)
    tx, ty = torch.from_numpy(x).float().to(dev), torch.from_numpy(y).float().to(dev)
    vx, vy, vo = (torch.from_numpy(a).float().to(dev) for a in (xt, yt, ot))
    start = {
        "teacher, its own inputs": weighted_error(teacher, vo, vy, w),
        "teacher, the probe's estimate": weighted_error(teacher, vx, vy, w),
    }
    print(json.dumps(start, indent=1), flush=True)
    optim = torch.optim.AdamW(student.mlp.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * max(len(tx) // args.batch, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, max(steps, 1))
    history = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        order = torch.randperm(len(tx), device=dev)
        for k in range(max(len(tx) // args.batch, 1)):
            b = order[k * args.batch : (k + 1) * args.batch]
            loss = ((student(tx[b]) - ty[b]) ** 2 * w).sum(dim=1).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
            sched.step()
        student.eval()
        row = {
            "epoch": epoch + 1,
            "test": weighted_error(student, vx, vy, w),
            "train": weighted_error(student, tx, ty, w),
        }
        student.train()
        history.append(row)
        print(f"epoch {epoch + 1}/{args.epochs} ({time.perf_counter() - started:.0f} s): {row}", flush=True)
    metrics = {"start": start, "final": history[-1], "history": history, "head": head, "filter": args.filter}
    torch.save(
        {
            "actor": student.state_dict(),
            "inputs": x.shape[1],
            "outputs": y.shape[1],
            "actor_terms": summary["actor_terms"],
            "heads": str(args.heads),
            "head": head,
            "filter": args.filter,
        },
        args.out / "student.pt",
    )
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    return metrics


def load_student(path: Path, device: str = "cpu") -> tuple[Actor, dict[str, Any]]:
    """A trained student (`student.pt`) and what it was trained with (its inputs' layout, the probe, the filter)."""
    saved = torch.load(path, map_location=device, weights_only=False)
    actor = Actor(saved["inputs"], saved["outputs"]).to(device)
    actor.load_state_dict(saved["actor"])
    return actor.eval(), {k: v for k, v in saved.items() if k != "actor"}


def main(argv: list[str] | None = None) -> None:
    """Command line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument(
        "--teacher", type=Path, required=True, help="the teacher's rsl_rl checkpoint (model_*.pt)"
    )
    parser.add_argument("--heads", type=Path, required=True, help="the probe's heads.pt")
    parser.add_argument("--head", default=None, help="the probe's head (default: its first prior head)")
    parser.add_argument("--filter", choices=("none", "mean"), default="mean")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    default = (
        "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    parser.add_argument("--device", default=default)
    args = parser.parse_args(argv)
    metrics = train(args)
    print(json.dumps({"start": metrics["start"], "final": metrics["final"]}, indent=1))


if __name__ == "__main__":
    main()
