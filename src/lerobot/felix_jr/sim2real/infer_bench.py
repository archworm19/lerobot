"""How fast a student's forward pass runs here: the wrist frame through DINOv2-S and the image student, batch 1.

  python -m lerobot.felix_jr.sim2real.infer_bench [--student <image student.pt>] [--threads 4] [--steps 50]
      [--device cpu|mps|cuda:0] [--int8] [--hub <torch hub dir>]

What a policy session's step costs on this computer (the Raspberry Pi, or the laptop): a 224 x 168 frame through
the frozen DINOv2-S (blocks 9-12, as the image student reads them) and the student (an untrained one of the same shape
if no `--student`), timed after a few warm-up passes; the median and the 90th percentile (ms), and the rate that
allows. `--int8`: the linear layers quantized to 8 bits (PyTorch's dynamic quantization, CPU only): what that buys
on a small CPU. DINOv2's weights come from torch hub (internet the first time, or `--hub` with them cached).
"""

import argparse
import statistics
import time
from pathlib import Path

import torch

from .image_student import ImageStudent, load_image_student, patches_of
from .probe_train import REFINE_BLOCKS, dinov2_small


def bench(
    student_path: Path | None, device: str, threads: int, steps: int, int8: bool, hub: Path | None
) -> dict[str, float]:
    """The timings (ms a step: median and p90; the rate)."""
    torch.set_num_threads(threads)
    dino = dinov2_small(device, hub)
    if student_path is not None:
        student, info = load_image_student(student_path, device)
        cols, blocks = len(info["columns"]), tuple(info["blocks"])
    else:
        cols, blocks = 28, REFINE_BLOCKS
        student = ImageStudent(cols, 6, (12, 16), blocks).to(device).eval()
    if int8:
        if device != "cpu":
            raise ValueError("--int8: the CPU only")
        engines = torch.backends.quantized.supported_engines
        # (ARM, the Pi's and Apple's: qnnpack; x86: fbgemm or onednn)
        engine = next((e for e in ("qnnpack", "fbgemm", "onednn", "x86") if e in engines), None)
        if engine is None:
            raise ValueError(f"no quantized engine here ({engines})")
        torch.backends.quantized.engine = engine
        dino = torch.ao.quantization.quantize_dynamic(dino, {torch.nn.Linear}, dtype=torch.qint8)
        student = torch.ao.quantization.quantize_dynamic(student, {torch.nn.Linear}, dtype=torch.qint8)
    frame = torch.randint(0, 256, (1, 168, 224, 3), dtype=torch.uint8, device=device)
    proprio, prior = torch.zeros(1, cols, device=device), torch.zeros(1, 8, device=device)
    times = []
    with torch.inference_mode():
        for k in range(steps + 5):
            started = time.perf_counter()
            action, _ = student(patches_of(dino, frame, blocks), proprio, prior)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            elif device == "mps":
                torch.mps.synchronize()
            else:
                float(action[0, 0])
            if k >= 5:  # (warm-up passes not counted)
                times.append(1000 * (time.perf_counter() - started))
    median = statistics.median(times)
    p90 = sorted(times)[int(0.9 * (len(times) - 1))]
    return {"median_ms": median, "p90_ms": p90, "rate_hz": 1000 / median}


def main(argv: list[str] | None = None) -> None:
    """Command line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--student", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--hub", type=Path, default=None)
    args = parser.parse_args(argv)
    r = bench(args.student, args.device, args.threads, args.steps, args.int8, args.hub)
    print(
        f"{args.device}{' int8' if args.int8 else ''}, {args.threads} threads: {r['median_ms']:.1f} ms a step "
        f"(p90 {r['p90_ms']:.1f}), {r['rate_hz']:.1f} Hz; the students were trained at 29 Hz (34 ms)"
    )


if __name__ == "__main__":
    main()
