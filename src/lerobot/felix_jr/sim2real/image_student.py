"""The image student: the teacher's action from the wrist frame itself, no privileged inputs, cloned from the teacher.

`docs/student_distillation.md` (the second student; its D1). Where `student_train`'s student reads the probe's cylinder
in the teacher's object columns, this one reads what the robot has:

- the wrist frame through the frozen DINOv2-S (`probe_train.features`: blocks 9-12's patch tokens, as the probe's
  refinement heads read them; `--camera-augment` / `--augment` as the probe's training);
- the head camera's fit (`head_prior`: simulated, one error an episode, carried with the jaws while held:
  `student_train.carried_priors`): real information on the robot, so not privileged;
- the actor's other observations (its 28 columns that are not the object's: joints, velocities, the last action...),
  normalized by the teacher's own statistics.

The network: the prior and the observations through a small MLP (the context), learned queries plus the context
attending over the projected patches (a learned position embedding added), then an MLP (ELU, the teacher's widths) to
the action; beside it an auxiliary head to the cylinder (`probe_train.loss`: centre, axis, size, in view), weighted
`--aux`: a regularizer, and a check that it sees the object. The loss: the squared error to the teacher's action (its
Gaussian's mean, `probe_data`), weighted per action by 1/std^2 (as `student_train`), plus the auxiliary's.

  python -m lerobot.felix_jr.sim2real.image_student --train <probe_data dir> --test <probe_data dir>
      --teacher <run>/train/model_600.pt --out <dir> [--epochs 20] [--batch 256] [--aux 0.5] [--camera-augment]
      [--augment]

Reported each epoch on the test frames: the weighted action error (`student_train`'s measure: compare its students'),
the auxiliary cylinder's centre error. Writes `<out>/student.pt` (`probe_loop --student` reads it: `kind` "image") and
`metrics.json`.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .probe_train import (
    DIM,
    OUT,
    PATCH,
    REFINE_BLOCKS,
    SIZE,
    VISIBLE_SHARE,
    augment,
    camera_augment,
    decode,
    dinov2_small,
    features,
    loader,
    loss as cylinder_loss,
    resized,
)
from .student_train import HIDDEN, NORM_EPS, carried_priors, load_teacher

OBJECT_TERMS = ("object_in_root", "object_in_pinch", "object_size")
WIDTH = 256  # the patches projected to this, the context and the queries too
QUERIES = 4
HEADS = 8


def proprio_columns(terms: dict[str, list[int]], width: int) -> np.ndarray:
    """The actor's observation's columns that are not the object's (the student's own readings)."""
    drop = np.zeros(width, bool)
    for name in OBJECT_TERMS:
        if name in terms:
            a, b = terms[name]
            drop[a:b] = True
    return np.flatnonzero(~drop)


class ImageStudent(nn.Module):
    """The action (and the cylinder) from the patch tokens, the observations and the prior (the module docstring)."""

    def __init__(
        self,
        proprio: int,
        actions: int,
        grid: tuple[int, int],
        blocks: tuple[int, ...] = REFINE_BLOCKS,
        width: int = WIDTH,
        queries: int = QUERIES,
        heads: int = HEADS,
        hidden: tuple[int, ...] = HIDDEN,
    ) -> None:
        """The layers; the normalizations at identity until set (`set_scales`)."""
        super().__init__()
        self.register_buffer("proprio_mean", torch.zeros(proprio))
        self.register_buffer("proprio_std", torch.ones(proprio))
        self.register_buffer("cylinder_scale", torch.stack([torch.zeros(8), torch.ones(8)]))
        self.project = nn.Linear(DIM * len(blocks), width)
        self.position = nn.Parameter(0.02 * torch.randn(grid[0] * grid[1], width))
        self.norm = nn.LayerNorm(width)
        self.context = nn.Sequential(nn.Linear(proprio + 8, width), nn.ELU(), nn.Linear(width, width))
        self.queries = nn.Parameter(0.02 * torch.randn(queries, width))
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        layers: list[nn.Module] = []
        size = queries * width + width
        for h in hidden:
            layers += [nn.Linear(size, h), nn.ELU()]
            size = h
        layers.append(nn.Linear(size, actions))
        self.trunk = nn.Sequential(*layers)
        self.aux = nn.Sequential(nn.Linear(queries * width + width, 256), nn.GELU(), nn.Linear(256, OUT))

    def set_scales(
        self, proprio_mean: torch.Tensor, proprio_std: torch.Tensor, cylinder: torch.Tensor
    ) -> None:
        """The observations' normalization (the teacher's) and the cylinder's standardization ((2, 8): mean, std)."""
        self.proprio_mean.copy_(proprio_mean)
        self.proprio_std.copy_(proprio_std)
        self.cylinder_scale.copy_(cylinder)

    def forward(
        self, patches: torch.Tensor, proprio: torch.Tensor, prior: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(the action (B, actions), the auxiliary cylinder (B, OUT), standardized).

        Of patches (B, P, DIM * blocks), the observations' own columns (B, proprio) and the prior (B, 8; pinch frame, m).
        """
        mean, std = self.cylinder_scale
        z = torch.cat(
            [(proprio - self.proprio_mean) / (self.proprio_std + NORM_EPS), (prior - mean) / std], dim=1
        )
        c = self.context(z)
        keys = self.norm(self.project(patches) + self.position)
        q = self.queries.unsqueeze(0) + c.unsqueeze(1)
        pooled, _ = self.attend(q, keys, keys, need_weights=False)
        h = torch.cat([pooled.flatten(1), c], dim=1)
        return self.trunk(h), self.aux(h)


def patches_of(dino: nn.Module, rgb: torch.Tensor, blocks: tuple[int, ...]) -> torch.Tensor:
    """The blocks' patch tokens side by side (B, P, DIM * blocks), of uint8 frames at the student's size."""
    feats = features(dino, rgb, blocks)
    return torch.cat([feats[b][1] for b in blocks], dim=-1)


class StudentData:
    """A `probe_data` folder recorded with the teacher's actions: the frames and what the student learns from."""

    def __init__(self, folder: Path) -> None:
        """Its labels and summary (the frames memory-mapped by the loader)."""
        z = np.load(folder / "labels.npz")
        self.folder = folder
        self.labels = {k: z[k] for k in z.files if k not in ("pools", "summary")}
        self.summary = json.loads((folder / "summary.json").read_text())
        if "action" not in self.labels:
            raise ValueError(
                f"{folder}: recorded without the teacher's actions (`probe_data` since 2026-11-28)"
            )
        self.n = len(self.labels["action"])
        obs = self.labels["obs"]
        self.columns = proprio_columns(self.summary["actor_terms"], obs.shape[1])
        self.proprio = obs[:, self.columns].astype(np.float32)
        self.action = self.labels["action"].astype(np.float32)
        self.cylinder = np.concatenate([self.labels["in_pinch"], self.labels["size"]], axis=1).astype(
            np.float32
        )
        self.visible = self.labels["visible"] > VISIBLE_SHARE

    def priors(self, seed: int, mean_size: np.ndarray) -> np.ndarray:
        """Every frame's prior (N, 8; pinch frame): the head's errors drawn with `seed`, carried with the jaws."""
        from .head_prior import HeadErrors, episode_errors, priors

        rounds, worlds = int(self.labels["round"].max()) + 1, int(self.labels["world"].max()) + 1
        table = episode_errors(rounds, worlds, HeadErrors(), np.random.default_rng(seed))
        root, pinch = priors(self.labels, np.arange(self.n), table, mean_size)
        return carried_priors(root, pinch, self.labels).astype(np.float32)

    def on_device(self, device: str, prior: np.ndarray) -> dict[str, torch.Tensor]:
        """What a batch indexes, as tensors on `device`."""
        arrays = {
            "proprio": self.proprio,
            "action": self.action,
            "cylinder": self.cylinder,
            "visible": self.visible,
            "prior": prior,
        }
        return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in arrays.items()}


def losses(
    student: ImageStudent,
    patches: torch.Tensor,
    b: dict[str, torch.Tensor],
    w: torch.Tensor,
    aux: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(the total loss, the weighted action error, the auxiliary's) of a batch `b`.

    `b`: `proprio`, `prior`, `action`, `cylinder`, `visible`, for the frames that gave `patches`.
    """
    action, cyl = student(patches, b["proprio"], b["prior"])
    act = ((action - b["action"]) ** 2 * w).sum(dim=1).mean()
    side = cylinder_loss(cyl, b["cylinder"], b["visible"], student.cylinder_scale)
    return act + aux * side, act, side


def batch_loss(
    student: ImageStudent,
    patches: torch.Tensor,
    t: dict[str, torch.Tensor],
    idx: torch.Tensor,
    w: torch.Tensor,
    aux: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(the total loss, the weighted action error, the auxiliary's) of a batch's frames `idx`."""
    return losses(student, patches, {k: v[idx] for k, v in t.items()}, w, aux)


@torch.no_grad()
def evaluate(
    student: ImageStudent,
    dino: nn.Module,
    data: StudentData,
    t: dict[str, torch.Tensor],
    w: torch.Tensor,
    size: tuple[int, int],
    blocks: tuple[int, ...],
    batch: int,
    workers: int,
    device: str,
) -> dict[str, float]:
    """The test frames' weighted action error and the auxiliary cylinder's centre error (mm, frames in view)."""
    student.eval()
    total, count, errors = 0.0, 0, []
    for frames, idx in loader(data.folder, batch, False, workers, device=device):
        rgb = resized(frames.to(device, non_blocking=True), size)
        idx = idx.to(device)
        action, cyl = student(patches_of(dino, rgb, blocks), t["proprio"][idx], t["prior"][idx])
        total += float(((action - t["action"][idx]) ** 2 * w).sum())
        count += len(idx)
        seen = t["visible"][idx]
        centre = decode(cyl, student.cylinder_scale)["center"]
        errors.append((1000 * (centre - t["cylinder"][idx, :3]).norm(dim=1))[seen].cpu())
    student.train()
    e = torch.cat(errors).numpy() if errors else np.zeros(0)
    return {
        "action": total / max(count, 1),
        "centre_mm_median": float(np.median(e)) if len(e) else float("nan"),
    }


def train(
    train_dir: Path,
    test_dir: Path,
    teacher_path: Path,
    out: Path,
    epochs: int = 20,
    batch: int = 256,
    lr: float = 3e-4,
    aux: float = 0.5,
    size: tuple[int, int] = SIZE,
    camera_augmented: bool = False,
    augmented: bool = False,
    workers: int = 8,
    device: str = "cuda:0",
    seed: int = 0,
    hub: Path | None = None,
    dino: nn.Module | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """The image student trained (the module docstring); returns the metrics.

    `dino`: given (a test's stand-in) or DINOv2-S; `max_steps`: at most this many batches an epoch (a check).
    """
    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    dino = dino if dino is not None else dinov2_small(device, hub)
    data, test = StudentData(train_dir), StudentData(test_dir)
    blocks = REFINE_BLOCKS
    grid = (size[1] // PATCH, size[0] // PATCH)
    # the cylinder's standardization (as the probe's: the frames in view; the axis as it is)
    seen = data.cylinder[data.visible] if data.visible.any() else data.cylinder
    mean, std = seen.mean(axis=0), seen.std(axis=0) + 1e-6
    mean[3:6], std[3:6] = 0.0, 1.0
    mean_size = mean[6:8].copy()
    teacher = load_teacher(teacher_path)
    cols = torch.from_numpy(data.columns)
    student = ImageStudent(len(data.columns), data.action.shape[1], grid, blocks).to(device)
    student.set_scales(
        teacher.mean[cols].to(device),
        teacher.std[cols].to(device),
        torch.from_numpy(np.stack([mean, std])).to(device),
    )
    action_std = data.summary.get("action_std") or [1.0] * data.action.shape[1]
    w = torch.tensor([1.0 / max(s, 0.05) ** 2 for s in action_std], device=device)
    t_test = test.on_device(
        device, test.priors(seed + 10_000, mean_size)
    )  # (the same priors every evaluation)
    batches = loader(data.folder, batch, True, workers, seed, device)
    per_epoch = min(len(batches), max_steps) if max_steps else len(batches)
    optim = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, max(epochs * per_epoch, 1))
    history = []
    started = time.perf_counter()
    for epoch in range(epochs):
        t = data.on_device(device, data.priors(seed + epoch, mean_size))  # (the head's errors drawn again)
        sums = torch.zeros(3, device=device)
        for step, (frames, idx) in enumerate(batches):
            if step >= per_epoch:
                break
            rgb = frames.to(device, non_blocking=True)
            rgb = camera_augment(rgb, size) if camera_augmented else resized(rgb, size)
            if augmented:
                rgb = augment(rgb)
            idx = idx.to(device, non_blocking=True)
            total, act, side = batch_loss(student, patches_of(dino, rgb, blocks), t, idx, w, aux)
            optim.zero_grad(set_to_none=True)
            total.backward()
            optim.step()
            sched.step()
            sums += torch.stack([total.detach(), act.detach(), side.detach()]) / per_epoch
        scores = evaluate(student, dino, test, t_test, w, size, blocks, batch, workers, device)
        row = {
            "epoch": epoch + 1,
            "loss": float(sums[0]),
            "action": float(sums[1]),
            "aux": float(sums[2]),
            "test": scores,
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        print(f"epoch {epoch + 1}/{epochs}: {json.dumps(row)}", flush=True)
    torch.save(
        {
            "kind": "image",
            "student": student.state_dict(),
            "proprio": len(data.columns),
            "outputs": data.action.shape[1],
            "columns": data.columns.tolist(),
            "actor_terms": data.summary["actor_terms"],
            "grid": list(grid),
            "size": list(size),
            "blocks": list(blocks),
            "teacher": str(teacher_path),
            "settings": {"train": str(train_dir), "test": str(test_dir), "epochs": epochs, "batch": batch,
                         "lr": lr, "aux": aux, "camera_augment": camera_augmented, "augment": augmented},
        },
        out / "student.pt",
    )  # fmt: skip
    metrics = {"final": history[-1] if history else None, "history": history}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    return metrics


def load_image_student(path: Path, device: str = "cpu") -> tuple[ImageStudent, dict[str, Any]]:
    """A trained image student (`student.pt`, `kind` "image") and what it reads (its columns, size, blocks)."""
    saved = torch.load(path, map_location=device, weights_only=False)
    if saved.get("kind") != "image":
        raise ValueError(f"{path}: not an image student")
    student = ImageStudent(saved["proprio"], saved["outputs"], tuple(saved["grid"]), tuple(saved["blocks"]))
    student.load_state_dict(saved["student"])
    return student.to(device).eval(), {k: v for k, v in saved.items() if k != "student"}


def main(argv: list[str] | None = None) -> None:
    """Command line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument(
        "--teacher", type=Path, required=True, help="the teacher's rsl_rl checkpoint (model_*.pt)"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--aux", type=float, default=0.5, help="the auxiliary cylinder loss's weight")
    parser.add_argument("--size", type=int, nargs=2, default=list(SIZE), metavar=("W", "H"))
    parser.add_argument("--camera-augment", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hub", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    metrics = train(
        args.train,
        args.test,
        args.teacher,
        args.out,
        args.epochs,
        args.batch,
        args.lr,
        args.aux,
        tuple(args.size),
        args.camera_augment,
        args.augment,
        args.workers,
        args.device,
        args.seed,
        args.hub,
        max_steps=args.max_steps,
    )
    print(json.dumps(metrics["final"], indent=1))


if __name__ == "__main__":
    main()
