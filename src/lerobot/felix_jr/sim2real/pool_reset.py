"""The start pool in the mjlab environment: a reset event term that writes one of the pool's starts into each world.

`PoolReset` is an mjlab class-based event term (`EventTermCfg(func=PoolReset, mode="reset", params=...)`). Its robot
is bound the mjlab way, `params["robot"]` a `SceneEntityCfg` that mjlab resolves against the scene before building the
term; its object is `params["object"]`, the object itself (an `mjlab_object.MjlabCylinder`: mjlab passes it through). Built once (`__init__`): the pool (`start_pool.StartPool`, its `.npz`)
read, laid out as the environment's model lays out its state, put on the device. At each reset (`__call__`), for each
world being reset: a pool drawn by `pool_weights`, then a start of it at random; its joints' positions and velocities,
its actuators' commands (and the robot's joint position targets, which mjlab derives the controls from) written.

A pool whose objects vary in size (`StartPool.sizes_vary`) also has each reset world's object made its start's: the
object writes itself (`write`: its shape's fields, its mass's randomization) and says what that needs declared
(`declaration`: this term's `model_fields` and `recompute`, read by mjlab once the term is built), and draws the error
in the size the actor is told (`draw_size_error`). Everything that knows the object's shape is the object's; this term
draws starts and writes state. The model is where each world's object size is kept (the object's `dims` read it); the
term keeps only what is not in the model: each world's start (`rows`: its pool, `pools_of_worlds`) and the episode's
size error (`size_error`), and, if the actor is told an estimated pose (`pose_estimate`), the episode's estimate
(`estimate`: the object's `draw_estimate`, from the start's own perception offset). A pool of one object declares nothing: no field per world, nothing recomputed.

A lift target (`params["lift_target"]`, `mjlab_env.env_cfg`'s): each reset world's target for the pinch point, its
start's planned grasp (`StartPool.grasp_pinch`) moved up by `up_m` (uniform in the range) and sideways by up to `side_m`
on each horizontal axis (uniform): the lift the harness would plan (`target`, root frame; `mjlab_task.lift_target_*`).

`pool_reset(env)`: the environment's term (mjlab's event manager keeps a built term in its config's `func`).
"""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .start_pool import POOLS, StartPool, _layout

if TYPE_CHECKING:
    import torch
    from mjlab.envs import ManagerBasedRlEnv

TERM = "reset_from_pool"  # the event term's name in `mjlab_env.env_cfg`


class PoolReset:
    """Mjlab reset event term: a start of the pool written into each world being reset (the module docstring)."""

    def __init__(self, cfg: Any, env: "ManagerBasedRlEnv") -> None:
        """Read the pool (`cfg.params["path"]`), lay it out as `env`'s model does, put it on the device."""
        import torch

        params = cfg.params
        self.path = str(params["path"])
        self.pool = StartPool.load(Path(self.path))
        self.sized = self.pool.sizes_vary
        if self.sized:  # (the object's fields per world, the constants recomputed: its `declaration`)
            self.model_fields, self.recompute = params["object"].declaration()
        m, dev = env.sim.mj_model, env.device
        qpos, qvel, ctrl = self.pool.layout(m)
        self.qpos = torch.as_tensor(qpos, device=dev, dtype=env.sim.data.qpos.dtype)
        self.qvel = torch.as_tensor(qvel, device=dev, dtype=env.sim.data.qvel.dtype)
        self.ctrl = torch.as_tensor(ctrl, device=dev, dtype=env.sim.data.ctrl.dtype)
        self.objects = torch.as_tensor(self.pool.objects, device=dev, dtype=torch.float32)
        self.perception = torch.as_tensor(self.pool.perception, device=dev, dtype=torch.float32)
        weights = dict(params["pool_weights"])
        self.members = [torch.as_tensor(np.flatnonzero(self.pool.pool == p), device=dev) for p in POOLS]
        w = np.array([weights.get(p, 0.0) if len(self.members[i]) else 0.0 for i, p in enumerate(POOLS)])
        if w.sum() <= 0:
            raise ValueError(f"no weighted pool has starts: {weights}")
        self.weights = torch.as_tensor(w / w.sum(), device=dev, dtype=torch.float32)
        # mjlab derives the controls from the robot's joint position targets (each step, and at a reset): the start's
        # commands go in as targets, by name (each actuator drives the joint it is named after)
        robot = params["robot"].name
        names = [n.split("/", 1)[-1] for n in env.scene[robot].joint_names]
        pairs = [(a, names.index(n)) for a, n in enumerate(_layout(m)["actuators"]) if n in names]
        self.target_columns = torch.as_tensor([a for a, _ in pairs], device=dev)
        self.target_joints = torch.as_tensor([j for _, j in pairs], device=dev)
        params["object"].ids(env)  # (refuses an object that is not what it says, now rather than later)
        self.object_q = env.scene[params["object"].entity].indexing.free_joint_q_adr[
            :3
        ]  # (its center's qpos)
        self.estimate = torch.zeros(
            env.num_envs, 6, device=dev
        )  # each episode's pose estimate (the object's)
        self.estimate[:, 5] = 1.0
        self.rows = torch.zeros(env.num_envs, dtype=torch.long, device=dev)  # each world's start
        self.size_error = torch.zeros(
            env.num_envs, 2, device=dev
        )  # the actor's radius and height off by this
        # each world's lift target (root frame), drawn at its reset about its start's planned grasp
        self.lift = params.get("lift_target")
        self.target = torch.zeros(env.num_envs, 3, device=dev)
        if self.lift is not None:
            if self.pool.grasp_pinch is None:
                raise ValueError(
                    f"{self.path}: no planned grasps for the lift target (`start_pool --add-grasps <bank> <pool>`)"
                )
            self.grasp = torch.as_tensor(self.pool.grasp_pinch, device=dev, dtype=torch.float32)

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: "torch.Tensor",
        path: str,
        pool_weights: Mapping[str, float],
        robot: Any,
        object: Any,  # noqa: A002  (the entity's role, as mjlab's own terms name theirs)
        lift_target: Mapping[str, Any] | None = None,
    ) -> None:
        """A start for each world in `env_ids` (the params are `__init__`'s, as mjlab passes them each call)."""
        if len(env_ids) == 0:
            return
        rows = self._draw(len(env_ids))
        self.rows[env_ids] = rows
        sim = env.sim
        sim.data.qpos[env_ids] = self.qpos[rows]
        sim.data.qvel[env_ids] = self.qvel[rows]
        sim.data.ctrl[env_ids] = self.ctrl[rows]
        env.scene[robot.name].set_joint_position_target(
            self.ctrl[rows][:, self.target_columns], joint_ids=self.target_joints, env_ids=env_ids
        )
        if object.pose_estimate:
            center = self.qpos[rows][:, self.object_q].float()
            self.estimate[env_ids] = object.draw_estimate(center, self.perception[rows])
        if self.sized:
            object.write(env, env_ids, self.objects[rows])
            self.size_error[env_ids] = object.draw_size_error(len(env_ids), rows.device)
        if self.lift is not None:
            self.target[env_ids] = self.draw_targets(rows)

    def draw_targets(self, rows: "torch.Tensor") -> "torch.Tensor":
        """Lift targets for the starts `rows` (root frame): each's planned grasp, up and sideways (the docstring)."""
        import torch

        assert self.lift is not None
        n, dev = len(rows), rows.device
        lo, hi = (float(v) for v in self.lift["up_m"])
        side = float(self.lift.get("side_m", 0.0))
        offset = torch.empty(n, 3, device=dev)
        offset[:, :2] = (2 * torch.rand(n, 2, device=dev) - 1) * side
        offset[:, 2] = lo + (hi - lo) * torch.rand(n, device=dev)
        return self.grasp[rows] + offset

    def _draw(self, n: int) -> "torch.Tensor":
        """`n` starts: a pool each by the weights, then a start of it at random."""
        import torch

        which = torch.multinomial(self.weights, n, replacement=True)
        rows = torch.empty(n, dtype=torch.long, device=self.weights.device)
        for i, members in enumerate(self.members):
            mask = which == i
            if mask.any():
                rows[mask] = members[torch.randint(len(members), (int(mask.sum()),), device=rows.device)]
        return rows

    def pools_of_worlds(self) -> list[str]:
        """Each world's start pool (its last reset's)."""
        return [str(p) for p in self.pool.pool[self.rows.cpu().numpy()]]


def pool_reset(env: "ManagerBasedRlEnv") -> PoolReset | None:
    """The environment's start-pool reset term (None: its starts are not a pool's)."""
    try:
        term = env.event_manager.get_term_cfg(TERM).func
    except (KeyError, ValueError):
        return None
    return term if isinstance(term, PoolReset) else None
