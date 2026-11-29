"""DAgger for the image student: it drives from the wrist frame, the teacher labels every step, it learns online.

`docs/student_distillation.md` (the image student, after its D1). As `student_dagger` (the slot student's), but the
student's inputs are images, so not every step can be kept:

- each iteration every training world plays an episode's length of steps (worlds that end are reset and go on), the
  student acting (`image_student.ImageStudent`: the frame through DINOv2-S, the actor's own columns, the head camera's
  simulated fit carried with the jaws: `probe_loop.Inputs("prior_only")`), the teacher's label from the step's own
  observation; who drives drawn per episode (the teacher with probability `--beta`, falling to 0 over
  `--beta-iterations`; default 0: from a warm start the teacher's share bought nothing, `student_dagger`'s result);
- every `--keep-every`-th step kept in a ring buffer in memory (`--buffer-frames`, the oldest overwritten: the frame at
  the student's size, ~113 kB at 224 x 168, its readings, prior, the teacher's label, the cylinder and whether in view
  for the auxiliary loss);
- then `--train-steps` batches, `--anchor-share` of each from the behavior-cloning recording (`--anchor`: the
  teacher's own states, so they are not forgotten), the rest from the buffer; the camera augmentations as the student
  was trained; the loss `image_student.losses` (the weighted action error plus the auxiliary cylinder's).

Every `--eval-every` iterations (and before the first) the student alone in the held-out pool's worlds
(`probe_loop.run`). Writes `<out>/student.pt` (`image_student`'s format) at each evaluation, the best as `best.pt`,
and `metrics.json`.

  python -m lerobot.felix_jr.sim2real.image_dagger <teacher run's train/> --checkpoint model_600.pt
      --student <image student.pt> --anchor <probe_data dir> --pool <train pool .npz> --test-pool <held-out .npz>
      --out <dir> [--worlds 1024] [--iterations 10] [--train-steps 1000] [--keep-every 3] [--buffer-frames 120000]
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import mjlab_object as obj
from .image_student import ImageStudent, StudentData, load_image_student, losses, patches_of
from .probe_data import object_share
from .probe_loop import Inputs, _image_student_policy, run
from .probe_train import VISIBLE_SHARE, augment, camera_augment, dinov2_small, resized
from .render_bench import SENSOR, camera_cfg
from .start_pool import POOLS
from .student_dagger import beta_at, teacher_std
from .student_train import Actor, load_teacher
from .videos import make_video_env


class RingBuffer:
    """The kept steps, in CPU memory, the oldest overwritten when full."""

    def __init__(
        self, capacity: int, frame: tuple[int, int, int], proprio: int, actions: int, pin: bool
    ) -> None:
        """Room for `capacity` steps: frames (H, W, 3) uint8 and their labels."""
        self.capacity, self.size, self.at = capacity, 0, 0
        self.data = {
            "frames": torch.empty((capacity, *frame), dtype=torch.uint8),
            "proprio": torch.empty(capacity, proprio),
            "prior": torch.empty(capacity, 8),
            "action": torch.empty(capacity, actions),
            "cylinder": torch.empty(capacity, 8),
            "visible": torch.empty(capacity, dtype=torch.bool),
        }
        if pin:
            self.data = {k: v.pin_memory() for k, v in self.data.items()}

    def add(self, chunk: dict[str, torch.Tensor]) -> None:
        """Steps (each field (n, ...)), written after the newest (wrapping round)."""
        n = len(chunk["frames"])
        idx = (self.at + torch.arange(n)) % self.capacity
        for k, v in chunk.items():
            self.data[k][idx] = v.to(self.data[k].dtype).cpu()
        self.at = int((self.at + n) % self.capacity)
        self.size = min(self.size + n, self.capacity)

    def sample(self, n: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
        """`n` steps drawn uniformly (with replacement) from those kept."""
        idx = torch.randint(self.size, (n,), generator=generator)
        return {k: v[idx] for k, v in self.data.items()}


class Anchor:
    """The behavior-cloning recording (`probe_data` with the teacher's actions): batches of the teacher's own states."""

    def __init__(self, folder: Path, mean_size: np.ndarray, seed: int) -> None:
        """Its frames (memory-mapped), the student's inputs and labels, a prior a frame (`StudentData.priors`)."""
        self.data = StudentData(folder)
        self.frames = np.load(folder / "frames.npy", mmap_mode="r")
        self.prior = self.data.priors(seed, mean_size)

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        """`n` frames drawn without replacement (read in order from the memory map)."""
        idx = np.sort(rng.choice(self.data.n, size=min(n, self.data.n), replace=False))
        d = self.data
        arrays = {
            "frames": self.frames[idx],
            "proprio": d.proprio[idx],
            "prior": self.prior[idx],
            "action": d.action[idx],
            "cylinder": d.cylinder[idx],
            "visible": d.visible[idx],
        }
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays.items()}


def collect(
    env: Any,
    wrapped: Any,
    teacher: Actor,
    student: ImageStudent,
    dino: Any,
    inputs: Inputs,
    info: dict[str, Any],
    buffer: RingBuffer,
    w: torch.Tensor,
    beta: float,
    noise: float,
    steps: int,
    keep_every: int,
) -> dict[str, float]:
    """An iteration's steps in every world from fresh resets, every `keep_every`-th kept in `buffer`; its stats.

    The stats: the student's share of steps driven, its weighted action error against the teacher's labels on every
    step (the new states, before training on them).
    """
    cyl = obj.of(env)
    n, dev = env.num_envs, env.device
    cols = torch.as_tensor(info["columns"], device=dev)
    size, blocks = tuple(info["size"]), tuple(info["blocks"])
    student.eval()
    err = torch.zeros((), device=dev)
    driven = torch.zeros((), device=dev)
    with torch.no_grad():
        obs, _ = wrapped.reset()
        fresh = torch.ones(n, dtype=torch.bool, device=dev)
        teacher_drives = torch.rand(n, device=dev) < beta
        scale = noise * torch.rand(n, 1, device=dev)
        for k in range(steps):
            inputs(fresh)
            prior = inputs.prior_now
            assert prior is not None
            actor = obs["actor"].float()
            proprio = actor[:, cols]
            rgb = resized(env.scene.sensors[SENSOR].data.rgb, size)
            act, _ = student(patches_of(dino, rgb, blocks), proprio, prior)
            label = teacher(actor)
            err = err + ((act - label) ** 2 * w).sum(dim=1).mean()
            driven = driven + (~teacher_drives).float().mean()
            if k % keep_every == 0:
                buffer.add(
                    {
                        "frames": rgb,
                        "proprio": proprio,
                        "prior": prior,
                        "action": label,
                        "cylinder": torch.cat([cyl.in_pinch(env), cyl.size(env)], dim=1),
                        "visible": object_share(env, cyl) > VISIBLE_SHARE,
                    }
                )
            drive = torch.where(teacher_drives[:, None], label, act)
            obs, _, dones, _ = wrapped.step(drive + scale * torch.randn_like(drive))
            fresh = dones.bool()
            teacher_drives = torch.where(fresh, torch.rand(n, device=dev) < beta, teacher_drives)
    return {"student_share": float(driven) / steps, "new_states_loss": float(err) / steps}


def train_steps(
    student: ImageStudent,
    optim: torch.optim.Optimizer,
    dino: Any,
    buffer: RingBuffer,
    anchor: Anchor | None,
    info: dict[str, Any],
    w: torch.Tensor,
    aux: float,
    steps: int,
    batch: int,
    anchor_share: float,
    camera_augmented: bool,
    augmented: bool,
    device: str,
    generator: torch.Generator,
    rng: np.random.Generator,
) -> dict[str, float]:
    """`steps` batches from the buffer (and the anchor's share); the mean losses."""
    size, blocks = tuple(info["size"]), tuple(info["blocks"])
    from_anchor = round(batch * anchor_share) if anchor is not None else 0
    sums = torch.zeros(3, device=device)
    student.train()
    for _ in range(steps):
        b = buffer.sample(batch - from_anchor, generator)
        if from_anchor:
            assert anchor is not None
            a = anchor.sample(from_anchor, rng)
            b = {k: torch.cat([b[k], a[k]]) for k in b}
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        rgb = b.pop("frames")
        rgb = camera_augment(rgb, size) if camera_augmented else resized(rgb, size)
        if augmented:
            rgb = augment(rgb)
        total, act, side = losses(student, patches_of(dino, rgb, blocks), b, w, aux)
        optim.zero_grad(set_to_none=True)
        total.backward()
        optim.step()
        sums += torch.stack([total.detach(), act.detach(), side.detach()]) / max(steps, 1)
    student.eval()
    return {"loss": float(sums[0]), "action": float(sums[1]), "aux": float(sums[2])}


def dagger(
    env: Any,
    wrapped: Any,
    test: tuple[Any, Any] | None,
    teacher: Actor,
    student: ImageStudent,
    saved: dict[str, Any],
    dino: Any,
    std: list[float],
    out: Path,
    anchor: Anchor | None = None,
    iterations: int = 10,
    beta: float = 0.0,
    beta_iterations: int = 0,
    train_steps_per_iteration: int = 1000,
    batch: int = 256,
    lr: float = 1e-4,
    aux: float = 0.5,
    anchor_share: float = 0.25,
    keep_every: int = 3,
    buffer_frames: int = 120_000,
    noise: float = 0.3,
    noise_m: float = 0.001,
    steps: int | None = None,
    eval_every: int = 2,
    camera_augmented: bool = True,
    augmented: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """The loop (the module docstring); `saved`: the starting student's `student.pt` (its format kept on saving)."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    dev = str(env.device)
    steps = steps or int(env.max_episode_length)
    teacher, student = teacher.to(dev).eval(), student.to(dev)
    w = torch.tensor(std, device=dev) ** -2
    size = tuple(saved["size"])
    buffer = RingBuffer(
        buffer_frames, (size[1], size[0], 3), saved["proprio"], saved["outputs"], dev.startswith("cuda")
    )
    optim = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    inputs = Inputs("prior_only", env, None, noise_m)
    history: list[dict[str, Any]] = []
    best = -1.0
    settings = {
        "iterations": iterations, "beta": beta, "beta_iterations": beta_iterations,
        "train_steps": train_steps_per_iteration, "batch": batch, "lr": lr, "aux": aux,
        "anchor_share": anchor_share if anchor is not None else 0.0, "keep_every": keep_every,
        "buffer_frames": buffer_frames, "noise": noise, "camera_augment": camera_augmented, "augment": augmented,
    }  # fmt: skip

    def save(name: str) -> None:
        torch.save(dict(saved, student=student.state_dict(), dagger=settings), out / name)

    def score(row: dict[str, Any], iteration: int) -> None:
        nonlocal best
        if test is None or (iteration % eval_every and iteration != iterations):
            return
        t_env, t_wrapped = test
        t_inputs = Inputs("prior_only", t_env, None, noise_m)
        policy = _image_student_policy(student, saved, t_env, t_inputs, dino)
        r = run(t_env, t_wrapped, policy, t_inputs, seed + 1000, steps)
        row["held_at_end"] = r["all"]["held_at_end"]
        row["held_ever"] = r["all"]["held_ever"]
        row["by_pool"] = {p: r[p]["held_at_end"] for p in POOLS if p in r}
        row["ended"] = r["ended"]
        row["lost_why"] = r.get("lost_why")
        save("student.pt")
        if row["held_at_end"] > best:
            best = row["held_at_end"]
            save("best.pt")

    def write() -> None:
        (out / "metrics.json").write_text(
            json.dumps(
                {"history": history, "settings": settings, "best_held_at_end": best}, indent=1, default=str
            )
        )

    started = time.perf_counter()
    row: dict[str, Any] = {"iteration": 0}
    score(row, 0)
    history.append(row)
    print(f"iteration 0 (the start): {json.dumps(row, default=str)}", flush=True)
    for it in range(1, iterations + 1):
        b = beta_at(it - 1, beta, beta_iterations) if beta_iterations > 0 else beta
        stats = collect(
            env, wrapped, teacher, student, dino, inputs, saved, buffer, w, b, noise, steps, keep_every
        )
        collected = time.perf_counter()
        trained = train_steps(
            student, optim, dino, buffer, anchor, saved, w, aux, train_steps_per_iteration, batch,
            anchor_share, camera_augmented, augmented, dev, generator, rng,
        )  # fmt: skip
        row = {
            "iteration": it,
            "beta": b,
            **stats,
            **trained,
            "kept": buffer.size,
            "train_seconds": time.perf_counter() - collected,
            "seconds": time.perf_counter() - started,
        }
        score(row, it)
        history.append(row)
        print(f"iteration {it}/{iterations}: {json.dumps(row, default=str)}", flush=True)
        write()
    if test is None:
        save("student.pt")
    write()
    return {"history": history, "settings": settings, "best_held_at_end": best}


def main(argv: list[str] | None = None) -> None:
    """The command line (the module docstring)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("train_dir", type=Path)
    parser.add_argument("--checkpoint", default="model_final.pt")
    parser.add_argument("--student", type=Path, required=True, help="the image student to start from")
    parser.add_argument(
        "--anchor", type=Path, default=None, help="the behavior-cloning recording (probe_data)"
    )
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--test-pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--test-worlds", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--beta-iterations", type=int, default=0)
    parser.add_argument("--train-steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--aux", type=float, default=0.5)
    parser.add_argument("--anchor-share", type=float, default=0.25)
    parser.add_argument("--keep-every", type=int, default=3)
    parser.add_argument("--buffer-frames", type=int, default=120_000)
    parser.add_argument("--noise", type=float, default=0.3)
    parser.add_argument("--steps", type=int, default=None, help="steps an iteration (default: an episode's)")
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--no-camera-augment", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--appearance", action="store_true", help="the look randomized (`appearance`)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hub", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    ckpt = args.train_dir / args.checkpoint
    student, _ = load_image_student(args.student, args.device)
    saved = {
        k: v
        for k, v in torch.load(args.student, map_location="cpu", weights_only=False).items()
        if k != "student"
    }
    settings = json.loads((args.train_dir / "settings.json").read_text())
    size = tuple(saved["size"])
    sensors = (camera_cfg(int(size[0]), int(size[1]), data_types=("rgb", "segmentation")),)
    env, wrapped = make_video_env(
        settings, args.worlds, args.device, args.pool, sensors=sensors, appearance=args.appearance
    )
    test = make_video_env(
        settings, args.test_worlds, args.device, args.test_pool, sensors=sensors, appearance=args.appearance
    )
    mean_size = student.cylinder_scale[0, 6:8].cpu().numpy()
    anchor = Anchor(args.anchor, mean_size, args.seed + 7) if args.anchor is not None else None
    metrics = dagger(
        env, wrapped, test, load_teacher(ckpt), student, saved, dinov2_small(args.device, args.hub),
        teacher_std(ckpt), args.out, anchor, args.iterations, args.beta, args.beta_iterations, args.train_steps,
        args.batch, args.lr, args.aux, args.anchor_share, args.keep_every, args.buffer_frames, args.noise,
        float(settings.get("object_noise_m", 0.001)), args.steps, args.eval_every, not args.no_camera_augment,
        not args.no_augment, args.seed,
    )  # fmt: skip
    print(json.dumps({"best_held_at_end": metrics["best_held_at_end"]}))


if __name__ == "__main__":
    main()
