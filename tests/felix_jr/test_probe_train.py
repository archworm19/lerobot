"""The vision probe's heads and objective (`sim2real/probe_train.py`), on made-up tokens (no DINOv2 needed)."""

import pytest

torch = pytest.importorskip("torch")

from lerobot.felix_jr.sim2real.probe_train import DIM, GRID, HEADS, OUT, decode, loss  # noqa: E402


def _tokens(b: int = 5) -> tuple["torch.Tensor", "torch.Tensor"]:
    return torch.randn(b, DIM), torch.randn(b, GRID[0] * GRID[1], DIM)


def test_each_head_maps_tokens_to_the_outputs():
    cls, patches = _tokens()
    for name, head in HEADS.items():
        assert head()(cls, patches).shape == (5, OUT), name
    attention = HEADS["attention"]()
    attention(cls, patches)
    assert attention.last_weights is not None and attention.last_weights.shape == (5, 4, GRID[0] * GRID[1])


def test_decoding_undoes_the_standardization_and_the_loss_is_zero_at_the_truth():
    mean = torch.tensor([0.01, -0.02, 0.05, 0.0, 0.0, 0.0, 0.02, 0.10])
    std = torch.tensor([0.02, 0.02, 0.03, 1.0, 1.0, 1.0, 0.005, 0.03])
    scale = torch.stack([mean, std])
    target = torch.tensor([[0.02, -0.01, 0.04, 0.0, 0.0, 1.0, 0.0225, 0.13]])
    z = (target - mean) / std
    out = torch.cat([z[:, :3], target[:, 3:6], z[:, 6:8], torch.tensor([[20.0]])], dim=1)
    d = decode(out, scale)
    assert torch.allclose(d["center"], target[:, :3], atol=1e-6)
    assert torch.allclose(d["size"], target[:, 6:8], atol=1e-6)
    assert bool(d["in_view"][0])
    assert float(loss(out, target, torch.tensor([True]), scale)) < 1e-6


def test_out_of_view_frames_teach_only_whether_the_object_is_in_view():
    scale = torch.stack([torch.zeros(8), torch.ones(8)])
    target = torch.zeros(2, 8)
    out = torch.zeros(2, OUT)
    out[:, 8] = -20.0  # (confidently out of view)
    out[1, :3] = 100.0  # (a wild center where nothing is seen: not penalized)
    unseen = torch.tensor([False, False])
    assert float(loss(out, target, unseen, scale)) < 1e-6


def test_every_grid_head_reads_its_blocks_side_by_side():
    """Each head of the grid takes its blocks' tokens concatenated (one block: DIM wide; four: 4 x DIM)."""
    from lerobot.felix_jr.sim2real.probe_train import GRID_SPECS, build, head_inputs

    feats = {b: (torch.randn(3, DIM), torch.randn(3, GRID[0] * GRID[1], DIM)) for b in (6, 9, 10, 11, 12)}
    names = set()
    for spec in GRID_SPECS:
        cls, patches = head_inputs(feats, spec)
        assert cls.shape == (3, DIM * len(spec.blocks)) and patches.shape[-1] == DIM * len(spec.blocks)
        assert build(spec)(cls, patches).shape == (3, OUT), spec.name
        names.add(spec.name)
    assert len(names) == len(GRID_SPECS)  # (no two heads share a name)


def test_the_heads_file_round_trips_with_its_specs(tmp_path):
    """Saved with their specs, the heads load back as they were (a multi-block head too); files without specs read as
    the basic heads."""
    from dataclasses import asdict

    from lerobot.felix_jr.sim2real.probe_train import BASIC_SPECS, HeadSpec, build, load_heads

    spec = HeadSpec("attn_L9-12_q16", "attention", (9, 10, 11, 12), 16)
    head = build(spec)
    scale = torch.stack([torch.zeros(8), torch.ones(8)])
    torch.save(
        {"heads": {spec.name: head.state_dict()}, "specs": {spec.name: asdict(spec)}, "scale": scale},
        tmp_path / "a.pt",
    )
    heads, specs, back = load_heads(tmp_path / "a.pt", "cpu")
    assert specs[spec.name] == spec and torch.equal(back, scale)
    for k, v in head.state_dict().items():
        assert torch.equal(heads[spec.name].state_dict()[k], v)
    legacy = {s.name: build(s).state_dict() for s in BASIC_SPECS}
    torch.save({"heads": legacy, "scale": scale}, tmp_path / "old.pt")
    heads, specs, _ = load_heads(tmp_path / "old.pt", "cpu")
    assert set(heads) == {"linear", "mean", "attention"} and specs["attention"].blocks == (12,)


def test_augmenting_changes_colours_but_keeps_the_frame():
    """Augmented frames: the same shape and type, different values, the structure kept (still correlated)."""
    from lerobot.felix_jr.sim2real.probe_train import augment

    g = torch.Generator().manual_seed(0)
    rgb = (torch.rand(8, 168, 224, 3, generator=g) * 255).to(torch.uint8)
    rgb[:, 60:110, 90:140] = torch.tensor([30, 60, 200], dtype=torch.uint8)  # (an object)
    out = augment(rgb, g)
    assert out.shape == rgb.shape and out.dtype == torch.uint8
    assert (out != rgb).float().mean() > 0.5
    a, b = rgb.float().flatten(1), out.float().flatten(1)
    corr = ((a - a.mean(1, keepdim=True)) * (b - b.mean(1, keepdim=True))).mean(1) / (a.std(1) * b.std(1))
    assert (corr > 0.7).all(), corr


def _camera():
    """A camera 15 cm behind the pinch point looking along the pinch frame's +z (a stand-in for the wrist camera)."""
    import numpy as np

    cam_from_pinch = np.eye(4)
    cam_from_pinch[2, 3] = 0.15
    k = np.array([[150.0, 0.0, 112.0], [0.0, 150.0, 84.0], [0.0, 0.0, 1.0]])
    return {"cam_from_pinch": cam_from_pinch, "k": k}


def test_a_prior_head_starts_as_the_prior_and_its_projection_is_right():
    """Untrained, every prior head returns its prior (the correction starts at none); the projector puts a point on
    the camera's axis at the image's center; a prior behind the camera has no valid point."""
    from lerobot.felix_jr.sim2real.probe_train import PRIOR_KINDS, HeadSpec, build, run_head
    from lerobot.felix_jr.sim2real.refine_heads import POINTS, Projector

    feats = {b: (torch.randn(3, DIM), torch.randn(3, GRID[0] * GRID[1], DIM)) for b in (9, 10, 11, 12)}
    prior = torch.tensor([[0.0, 0.0, 0.05, 0.0, 1.0, 0.0, 0.02, 0.1]] * 3)
    prior_z = prior.clone()
    for kind in PRIOR_KINDS:
        spec = HeadSpec(kind, kind, (9, 10, 11, 12), 4)
        out = run_head(build(spec, _camera()), spec, feats, prior_z, prior)
        assert out.shape == (3, OUT), kind
        assert torch.allclose(out[:, :8], prior_z, atol=1e-6), kind
    proj = Projector(**_camera())
    grid, valid = proj(prior)
    assert grid.shape == (3, POINTS, 2) and valid[:, 0].all()
    assert torch.allclose(grid[:, 0], torch.zeros(3, 2), atol=1e-6)  # (the center on the camera's axis)
    behind = prior.clone()
    behind[:, 2] = -0.5
    assert not proj(behind)[1].any()


def test_prior_heads_learn_to_correct_and_need_a_prior():
    """A few steps on made-up data reduce a prior head's loss; called without a prior it refuses."""
    import pytest

    from lerobot.felix_jr.sim2real.probe_train import HeadSpec, build, loss, run_head

    torch.manual_seed(0)
    spec = HeadSpec("prior_sample", "prior_sample", (12,), 4)
    head = build(spec, _camera())
    feats = {12: (torch.randn(16, DIM), torch.randn(16, GRID[0] * GRID[1], DIM))}
    target = torch.tensor([[0.01, 0.0, 0.05, 0.0, 1.0, 0.0, 0.02, 0.1]] * 16)
    prior = target.clone()
    prior[:, 0] += 0.02
    scale = torch.stack([torch.zeros(8), torch.ones(8)])
    seen = torch.ones(16, dtype=torch.bool)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    first = None
    for _ in range(30):
        value = loss(run_head(head, spec, feats, prior, prior), target, seen, scale)
        first = float(value) if first is None else first
        opt.zero_grad()
        value.backward()
        opt.step()
    assert float(value) < 0.5 * first
    with pytest.raises(ValueError):
        run_head(head, spec, feats)


def test_the_iterative_head_starts_as_its_prior_and_runs_its_rounds():
    """Untrained, every variant (shared or not, the pinch frame's or the image's corrections) returns its prior (in the
    image's terms that is a projection there and back: exact); a shared head runs more rounds when asked, a separate
    one its own; each round's output kept."""
    import numpy as np

    from lerobot.felix_jr.sim2real.probe_train import HeadSpec, build, run_head

    camera = _camera() | {"scale": np.stack([np.zeros(8), np.ones(8)])}
    feats = {12: (torch.randn(3, DIM), torch.randn(3, GRID[0] * GRID[1], DIM))}
    prior = torch.tensor([[0.01, -0.02, 0.05, 0.0, 1.0, 0.0, 0.02, 0.1]] * 3)
    for shared in (True, False):
        for space in ("pinch", "image"):
            spec = HeadSpec("i", "prior_iter", (12,), rounds=3, shared=shared, space=space)
            head = build(spec, camera)
            out = run_head(head, spec, feats, prior, prior)
            assert torch.allclose(out[:, :8], prior, atol=1e-5), (shared, space)
            assert len(head.round_outputs) == 3
            head.eval_rounds = 5
            run_head(head, spec, feats, prior, prior)
            assert len(head.round_outputs) == (5 if shared else 3), (shared, space)


def test_the_iterative_head_learns_with_a_loss_on_every_round():
    import numpy as np

    from lerobot.felix_jr.sim2real.probe_train import HeadSpec, build, loss, run_head

    torch.manual_seed(0)
    spec = HeadSpec("i", "prior_iter", (12,), rounds=3, shared=True)
    head = build(spec, _camera() | {"scale": np.stack([np.zeros(8), np.ones(8)])})
    feats = {12: (torch.randn(16, DIM), torch.randn(16, GRID[0] * GRID[1], DIM))}
    target = torch.tensor([[0.01, 0.0, 0.05, 0.0, 1.0, 0.0, 0.02, 0.1]] * 16)
    prior = target.clone()
    prior[:, 0] += 0.02
    scale = torch.stack([torch.zeros(8), torch.ones(8)])
    seen = torch.ones(16, dtype=torch.bool)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    values = []
    for _ in range(30):
        run_head(head, spec, feats, prior, prior)
        value = sum(loss(o, target, seen, scale) for o in head.round_outputs) / 3
        values.append(float(value))
        opt.zero_grad()
        value.backward()
        opt.step()
    assert values[-1] < 0.5 * values[0]


def test_a_compiled_head_compiles_one_graph_for_training_and_its_sweep_stays_under_the_limit():
    """torch.compile (aot_eager: Dynamo's tracing as on the GPU, no code generated): a shared iterative head's training
    steps compile one graph, however many; evaluation (no grad, a short last batch, the rounds swept) adds a few and
    stays within `COMPILE_GRAPHS` (past Dynamo's limit it would run uncompiled)."""
    import numpy as np
    import torch._dynamo
    from torch._dynamo.utils import counters

    from lerobot.felix_jr.sim2real.probe_train import (
        COMPILE_GRAPHS,
        EVAL_ROUNDS,
        HeadSpec,
        build,
        loss,
        run_head,
    )

    torch._dynamo.reset()
    counters.clear()
    spec = HeadSpec("i", "prior_iter", (12,), rounds=3, shared=True)
    head = build(spec, _camera() | {"scale": np.stack([np.zeros(8), np.ones(8)])})
    head.compile(backend="aot_eager")
    scale = torch.stack([torch.zeros(8), torch.ones(8)])
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)

    def batch(n):
        feats = {12: (torch.randn(n, DIM), torch.randn(n, GRID[0] * GRID[1], DIM))}
        prior = torch.tensor([[0.01, -0.02, 0.05, 0.0, 1.0, 0.0, 0.02, 0.1]]).repeat(n, 1)
        return feats, prior

    for _ in range(6):
        feats, prior = batch(8)
        run_head(head, spec, feats, prior, prior)
        value = sum(loss(o, prior, torch.ones(8, dtype=torch.bool), scale) for o in head.round_outputs)
        opt.zero_grad()
        value.backward()
        opt.step()
    assert counters["stats"]["unique_graphs"] == 1
    head.eval()
    with torch.no_grad():
        for n in (8, 5):
            feats, prior = batch(n)
            run_head(head, spec, feats, prior, prior)
            for r in EVAL_ROUNDS:
                head.eval_rounds = r
                run_head(head, spec, feats, prior, prior)
            head.eval_rounds = None
    assert counters["stats"]["unique_graphs"] <= COMPILE_GRAPHS


def test_heads_read_frames_of_their_own_size():
    """A head of another size (448 x 336: a 24 x 32 patch grid) runs on its own grid, its prior projected at its size;
    frames are area-averaged down to a head's size; a run trains at one size."""
    from dataclasses import replace

    import numpy as np

    from lerobot.felix_jr.sim2real.probe_train import (
        PRIOR_KINDS,
        HeadSpec,
        build,
        resized,
        run_head,
        run_size,
    )
    from lerobot.felix_jr.sim2real.refine_heads import Projector

    big = (448, 336)
    assert HeadSpec("a", "attention").grid == GRID and HeadSpec("a", "attention", size=big).grid == (24, 32)
    feats = {b: (torch.randn(2, DIM), torch.randn(2, 24 * 32, DIM)) for b in (9, 10, 11, 12)}
    prior = torch.tensor([[0.0, 0.0, 0.05, 0.0, 1.0, 0.0, 0.02, 0.1]] * 2)
    camera = _camera()
    camera["k"] = camera["k"] * np.array([[2.0], [2.0], [1.0]])  # (the same lens at twice the size)
    camera["scale"] = np.stack([np.zeros(8), np.ones(8)])
    for kind in ("attention", *PRIOR_KINDS):
        spec = HeadSpec(kind, kind, (9, 10, 11, 12), 4, size=big)
        head = build(spec, camera)
        out = run_head(head, spec, feats, prior.clone(), prior)
        assert out.shape == (2, OUT), kind
    small, large = Projector(**_camera()), Projector(camera["cam_from_pinch"], camera["k"], image=(336, 448))
    off_axis = prior.clone()
    off_axis[:, 0] = 0.02
    assert torch.allclose(small(off_axis)[0], large(off_axis)[0], atol=1e-5)  # (the same place in the image)

    frames = torch.zeros(1, 336, 448, 3, dtype=torch.uint8)
    frames[:, ::2] = 200  # (every other row bright: an area average of 100)
    down = resized(frames, (224, 168))
    assert down.shape == (1, 168, 224, 3) and (down == 100).all()
    assert resized(down, (224, 168)) is down
    assert run_size([HeadSpec("a", "attention", size=big)]) == big
    with pytest.raises(ValueError, match="several sizes"):
        run_size([HeadSpec("a", "attention"), replace(HeadSpec("b", "mean"), size=big)])


def test_flagged_frames_are_left_out_and_a_held_object_may_move(tmp_path):
    """`ProbeData.kept`: a frame whose object moved (unless held) or tilted past the limits is not kept, and the
    training loader reads only the kept frames; without limits (or without the flags), every frame."""
    import numpy as np

    from lerobot.felix_jr.sim2real.probe_train import ProbeData, loader

    n = 6
    np.save(
        tmp_path / "frames.npy",
        np.arange(n, dtype=np.uint8)[:, None, None, None].repeat(4, 1).repeat(4, 2).repeat(3, 3),
    )
    moved = np.array([0.0, 0.002, 0.05, 0.05, 0.0, 0.0])
    tilt = np.array([0.0, 1.0, 0.0, 0.0, 30.0, 2.0])
    held = np.array([0, 0, 0, 1, 0, 1])  # (frame 3: moved 5 cm, but held: lifted, not knocked)
    np.savez(
        tmp_path / "labels.npz",
        in_pinch=np.zeros((n, 6)),
        visible=np.ones(n),
        moved=moved,
        tilt=tilt,
        held=held,
    )
    data = ProbeData(tmp_path, max_moved_m=0.01, max_tilt_deg=10.0)
    assert data.kept.tolist() == [True, True, False, True, False, True]
    assert ProbeData(tmp_path).kept.all()
    seen = sorted(
        int(i) for _, idx in loader(tmp_path, 2, True, 0, keep=np.flatnonzero(data.kept)) for i in idx
    )
    assert seen == [0, 1, 3, 5]


def test_the_camera_augmentation_keeps_the_frame_and_draws_its_effects():
    """`camera_augment`: uint8 frames of the same shape back; a grey frame stays near grey (noise, vignetting and JPEG
    small), its corners no brighter than its centre; an edge comes back softer on average (the blurs); the same
    generator's draw again gives the same frames."""
    from lerobot.felix_jr.sim2real.probe_train import camera_augment

    grey = torch.full((16, 168, 224, 3), 128, dtype=torch.uint8)
    out = camera_augment(grey, generator=torch.Generator().manual_seed(0))
    assert out.shape == grey.shape and out.dtype == torch.uint8
    f = out.float()
    assert abs(f.mean().item() - 128) < 12 and f.std().item() < 20
    assert (
        f[:, :10, :10].mean() <= f[:, 79:89, 107:117].mean() + 1
    )  # (vignetting: the corners darker, if anything)

    edge = torch.zeros(16, 168, 224, 3, dtype=torch.uint8)
    edge[:, :, 112:] = 255
    soft = camera_augment(edge, generator=torch.Generator().manual_seed(1)).float()
    step = (soft[:, 60:108, 113] - soft[:, 60:108, 110]).mean()  # (the jump across the edge, 3 px apart)
    assert step < 250  # (sharp: 255)
    again = camera_augment(edge, generator=torch.Generator().manual_seed(1)).float()
    assert torch.equal(soft, again)


def test_the_camera_augmentation_resizes_and_never_waits_on_the_device():
    """`camera_augment` to a size: frames of that size back (noise and JPEG before the resize, the optics after); its
    work never reads a value back to the host (a CUDA synchronization's check, where CUDA is)."""
    from lerobot.felix_jr.sim2real.probe_train import camera_augment

    frames = torch.randint(0, 255, (4, 336, 448, 3), dtype=torch.uint8)
    out = camera_augment(frames, (224, 168), generator=torch.Generator().manual_seed(2))
    assert out.shape == (4, 168, 224, 3) and out.dtype == torch.uint8
    if torch.cuda.is_available():
        gpu = frames.cuda()
        camera_augment(gpu, (224, 168))  # (warm: the first call's allocations)
        torch.cuda.set_sync_debug_mode("error")
        try:
            camera_augment(gpu, (224, 168))
        finally:
            torch.cuda.set_sync_debug_mode("default")
