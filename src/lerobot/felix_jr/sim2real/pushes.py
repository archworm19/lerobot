"""Pushes on the held object: random forces while it is held, so a grasp holds only if it is firm (`mjlab_env.env_cfg`).

`HeldPushes` is an mjlab class-based event term run in "step" mode: mjlab calls it each policy step after the rewards
(so it sees the state they scored, `mjlab_task.held` included), and what it writes to MuJoCo's `xfrc_applied` (the
object body's force and torque, world frame, about its centre of mass; sticky until overwritten) acts on the next
step's physics. Per world, independent timers:

- **a cooldown** (`cooldown_s`, uniform) that runs down only while the object is held; when it is out, a push starts:
- **its force:** a random direction (uniform on the sphere; horizontal in `horizontal_share` of pushes), its size a share of
  the world's object's weight (`weight_scale`, uniform, times `scale`: the curriculum's knob), applied at a random
  point of the cylinder's side (its radius, a height along it): the off-centre point's torque tips as well as pushes;
- **held for its duration** (`duration_s`, uniform) even if `held` lapses (a push that tilts the bottle past held's
  limit is not let off), stopped early only if a finger leaves the object (dropped: no point pushing it about);
- then a new cooldown. A share of episodes (`episode_share`, drawn at each reset) has pushes at all; the rest none.

**The curriculum** (`target_survival`, e.g. 0.75): the share of pushes survived, a running mean over the pushes that
end (each push weighted alike: `SURVIVAL_EMA` a push), steers `scale` each step, multiplied by
exp(`adapt_rate` x (survival - target)), within `scale_bounds`: pushes grow while most are survived and shrink while
most are lost, so they stay where there is something to learn (OmniReset's stability curriculum, its schedule ours).
`horizontal_share`: that share of pushes horizontal (the hard direction; the rest any direction).

Cleared at each world's reset (`reset`: `xfrc_applied` is not reset by mjlab). Counted: pushes started, and of those
ended, the share still held at their end (survived) against lost (a finger off, or held lapsed by the end): logged each
step in `env.extras["log"]` (rsl_rl's per-iteration means, tensorboard's `Pushes/...`).

**The push test** (`test=True`: `hold_eval --push-test`): one push an episode in every world, `at_s` of held time
after the grasp, its size and duration fixed (the ranges' lower ends), horizontal: then held at the end is the share
that survived it (RobustDexGrasp's test: a fixed force, a random direction).
"""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

GRAVITY = 9.81
# the defaults (`mjlab_env.PUSHES`): pushes of a third to all of the object's weight, a tenth to half a second, every
# half to two seconds of holding, in three episodes of four
WEIGHT_SCALE = (0.3, 1.0)
DURATION_S = (0.1, 0.5)
COOLDOWN_S = (0.5, 2.0)
EPISODE_SHARE = 0.75
SURVIVAL_EMA = 0.002  # the running survival's weight a push (~500 pushes: about an iteration at 4096 worlds)
ADAPT_RATE = (
    0.01  # the scale's log-change a step per unit of survival above the target (~doubles in 15 iterations)
)
SCALE_BOUNDS = (0.25, 4.0)


def _uniform(lo_hi: Sequence[float], n: int, device: Any) -> torch.Tensor:
    lo, hi = (float(v) for v in lo_hi)
    return lo + (hi - lo) * torch.rand(n, device=device)


class HeldPushes:
    """Mjlab step event term: random pushes on the object while it is held (the module docstring)."""

    def __init__(self, cfg: Any, env: "ManagerBasedRlEnv") -> None:
        """The object, the ranges, the per-world timers and the push in force."""
        p = cfg.params
        self.obj = p["obj"]
        self.entity = env.scene[self.obj.entity]
        if self.entity.num_bodies != 1:
            raise ValueError(
                f"pushes need a one-body object, {self.obj.entity!r} has {self.entity.num_bodies}"
            )
        self.body = int(self.entity.indexing.body_ids[0])
        self.weight_scale = tuple(p.get("weight_scale", WEIGHT_SCALE))
        self.duration_s = tuple(p.get("duration_s", DURATION_S))
        self.cooldown_s = tuple(p.get("cooldown_s", COOLDOWN_S))
        self.episode_share = float(p.get("episode_share", EPISODE_SHARE))
        self.test = bool(p.get("test", False))
        self.at_s = float(p.get("at_s", 1.0))
        n, dev = env.num_envs, env.device
        self.device = dev
        # the curriculum's knob (every push's size times this; a tensor: steered on the device, no host sync)
        self.scale = torch.tensor(float(p.get("scale", 1.0)), device=dev)
        target = p.get("target_survival")
        self.target_survival = None if target is None else float(target)
        self.adapt_rate = float(p.get("adapt_rate", ADAPT_RATE))
        self.scale_bounds = tuple(float(v) for v in p.get("scale_bounds", SCALE_BOUNDS))
        self.survival = torch.tensor(
            self.target_survival or 1.0, device=dev
        )  # (the running mean, from the target)
        self.horizontal_share = 1.0 if p.get("horizontal", False) else float(p.get("horizontal_share", 0.0))
        self.left = torch.zeros(n, device=dev)  # the push's time left (s); 0: none
        self.cool = torch.zeros(n, device=dev)  # the cooldown's time left (s), run down while held
        self.held_s = torch.zeros(n, device=dev)  # the test's: held time so far this episode
        self.pushed = torch.zeros(n, dtype=torch.bool, device=dev)  # the test's: this episode's push given
        self.enabled = torch.zeros(n, dtype=torch.bool, device=dev)
        self.force = torch.zeros(n, 3, device=dev)
        self.torque = torch.zeros(n, 3, device=dev)
        self.started = torch.zeros((), device=dev)
        self.survived = torch.zeros((), device=dev)
        self.lost = torch.zeros((), device=dev)
        self.reset(None)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """The reset worlds' push cleared, their timers drawn again, whether their episode has pushes drawn."""
        with torch.inference_mode(
            False
        ):  # (the buffers stay ordinary tensors: reset and stepped in either mode)
            ids = slice(None) if env_ids is None else env_ids
            k = int(self.left[ids].numel())
            self.left[ids] = 0.0
            self.cool[ids] = _uniform(self.cooldown_s, k, self.device)
            self.held_s[ids] = 0.0
            self.pushed[ids] = False
            self.enabled[ids] = (
                torch.ones(k, dtype=torch.bool, device=self.device)
                if self.test
                else torch.rand(k, device=self.device) < self.episode_share
            )
            self.force[ids] = 0.0
            self.torque[ids] = 0.0
            self._write()

    def _write(self) -> None:
        """The pushes in force into MuJoCo's `xfrc_applied` (zero where none)."""
        on = (self.left > 0).float()[:, None]
        self.entity.write_external_wrench_to_sim(
            (self.force * on)[:, None, :], (self.torque * on)[:, None, :]
        )

    def _candidates(self, env: "ManagerBasedRlEnv") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A push drawn for every world (force, torque about the centre, duration); kept only where one starts.

        Every world's, not the starting ones' only: no host sync (no `nonzero`) on the GPU.
        """
        from .mjlab_object import rotate

        n, dev = self.left.shape[0], self.device
        mass = env.sim.model.body_mass
        mass = mass[:, self.body] if mass.ndim == 2 else mass[self.body].expand(n)
        if self.test:
            size = torch.full((n,), float(self.weight_scale[0]), device=dev)
            duration = torch.full((n,), float(self.duration_s[0]), device=dev)
        else:
            size = _uniform(self.weight_scale, n, dev)
            duration = _uniform(self.duration_s, n, dev)
        direction = torch.randn(n, 3, device=dev)
        flat = torch.rand(n, device=dev) < (1.0 if self.test else self.horizontal_share)
        direction[:, 2] = torch.where(flat, torch.zeros_like(direction[:, 2]), direction[:, 2])
        direction = torch.nn.functional.normalize(direction, dim=1)
        force = direction * (self.scale * size * mass.float() * GRAVITY)[:, None]
        # a point on the cylinder's side (its frame: z along the axis), its offset from the centre in the world frame
        radius, height = self.obj.size(env).float().unbind(dim=1)
        angle = 2 * math.pi * torch.rand(n, device=dev)
        local = torch.stack(
            [
                radius * torch.cos(angle),
                radius * torch.sin(angle),
                (torch.rand(n, device=dev) - 0.5) * height,
            ],
            dim=1,
        )
        offset = rotate(self.entity.data.root_link_quat_w.float(), local)
        return force, torch.linalg.cross(offset, force), duration

    def __call__(self, env: "ManagerBasedRlEnv", env_ids: Any = None, **params: Any) -> None:
        """One policy step: the pushes in force run down (or stop: dropped), new ones start where due."""
        with torch.inference_mode(False):
            self._step(env)

    def _step(self, env: "ManagerBasedRlEnv") -> None:
        """`__call__`'s body: every update in place (no host sync)."""
        from . import mjlab_task as task

        dt = env.step_dt
        held = task.held(env, self.obj) > 0
        touching = task.both_fingers(env) > 0
        active = self.left > 0
        left = torch.where(active, self.left - dt, self.left)
        dropped = active & ~touching
        ended = active & (left <= 0) & ~dropped
        kept = (ended & held).sum()
        gone = (ended & ~held).sum() + dropped.sum()
        self.survived += kept
        self.lost += gone
        if self.target_survival is not None and not self.test:
            # (the running survival: each ended push weighted `SURVIVAL_EMA`; then the scale steered toward the target)
            count = (kept + gone).float()
            weight = 1.0 - (1.0 - SURVIVAL_EMA) ** count
            self.survival += weight * (kept.float() / count.clamp(min=1.0) - self.survival)
            step = torch.exp(self.adapt_rate * (self.survival - self.target_survival))
            self.scale.copy_((self.scale * step).clamp(*self.scale_bounds))
        left = torch.where(dropped, torch.zeros_like(left), left)
        finished = active & (left <= 0)
        idle = left <= 0
        if self.test:
            self.held_s.copy_(torch.where(held, self.held_s + dt, self.held_s))
            start = idle & held & self.enabled & ~self.pushed & (self.held_s >= self.at_s)
            self.pushed |= start
        else:  # (after a push, the next cooldown; it runs down only while held)
            cool = torch.where(finished, _uniform(self.cooldown_s, len(left), self.device), self.cool)
            cool = torch.where(idle & held, cool - dt, cool)
            self.cool.copy_(cool)
            start = idle & held & self.enabled & (self.cool <= 0)
        force, torque, duration = self._candidates(env)
        self.force.copy_(torch.where(start[:, None], force, self.force))
        self.torque.copy_(torch.where(start[:, None], torque, self.torque))
        self.left.copy_(torch.where(start, duration, left))
        self.started += start.sum()
        self._write()
        log = env.extras.setdefault("log", {})  # (tensors: rsl_rl reduces them once an iteration)
        done = self.survived + self.lost
        log["Pushes/started"] = self.started.clone()
        log["Pushes/survived_share"] = self.survived / done.clamp(min=1)
        log["Pushes/active_share"] = (self.left > 0).float().mean()
        log["Pushes/scale"] = self.scale.clone()
        log["Pushes/survival_running"] = self.survival.clone()

    def stats(self) -> dict[str, float]:
        """Pushes started, survived and lost so far (counts), and the share survived of those ended."""
        done = float(self.survived + self.lost)
        return {
            "started": float(self.started),
            "survived": float(self.survived),
            "lost": float(self.lost),
            "survived_share": float(self.survived) / done if done else float("nan"),
        }
