"""An upstream planner that fills part of the policy observation, trained by supervision from env samples.

ACP stage 2 (He et al., arXiv:2610.31608): a contact planner predicts the tracker's contact targets from its own
observation group. At every ``act`` it runs (without gradients) and its decoded targets replace the target slot of
the policy observation in the environments whose gate observation is set; the composed observation is what PPO
stores, so minibatches never re-run the planner. The environment labels finished episodes in hindsight and sends
the samples in ``infos[planner_samples_key]``; they go into a FIFO replay buffer, and after every PPO update the
planner takes a few optimizer steps on batches from it. The planner predictions are also returned to the
environment (``get_policy_feedback``) for rewards that follow them.

Normalization: the runner normalizes the policy observation before ``act``. The planner writes its targets after
that, normalized with the policy normalizer's current statistics of the slot (``(x - mean) / (std + eps)``, no
statistics update), so the actor sees planner and environment targets on the same scale as in a stage that only
had environment targets, and a checkpoint of that stage keeps its normalizer. The slot's statistics keep being
updated from the environment's (reference) targets, which every env still emits. The planner group must not be
normalized by the runner: the decoded targets are observed terrain points and must stay in meters (the planner
normalizes its context itself).
"""

from __future__ import annotations

import importlib
import inspect
import os
from collections import defaultdict
from typing import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim

import instinct_rl.modules as instinct_modules
from instinct_rl.algorithms.ppo import PPO
from instinct_rl.modules.contact_planner import ContactPlanner
from instinct_rl.modules.normalizer import EmpiricalNormalization
from instinct_rl.storage.replay_storage import (
    EpisodicQualityReplayBuffer,
    FifoReplayBuffer,
    PartitionedReplayBuffer,
    TensorSpec,
)
from instinct_rl.utils.utils import get_subobs_indexing_by_components, get_subobs_size

#: Keys of the samples the environment sends (cross-repo contract, see the ACP reproduction plan, Sec. 8).
PLANNER_SAMPLE_KEYS = ("planner_obs", "target_pos", "target_valid")
#: With a partitioned replay the samples also carry their partition and group ids.
PARTITIONED_SAMPLE_KEYS = PLANNER_SAMPLE_KEYS + ("partition", "group")
#: ``buffer_id`` of a sample -> the replay it goes to (with a goal replay).
REPLAY_OF_BUFFER_ID = {0: "ref", 1: "goal"}
#: Prefix of each replay's logged statistics.
REPLAY_STAT_PREFIX = {"ref": "planner", "goal": "planner_goal"}

ReplayBuffer = FifoReplayBuffer | PartitionedReplayBuffer | EpisodicQualityReplayBuffer


class PlannerAlgoMixin:
    """Trains a planner (:class:`~instinct_rl.modules.contact_planner.ContactPlanner`) next to the base algorithm.

    Args:
        planner_class_name: Planner class in ``instinct_rl.modules`` or ``"module.path:Class"``.
        planner_kwargs: Its constructor arguments, besides ``input_segments`` (the planner obs group's segments).
        planner_obs_group: Observation group the planner reads.
        planner_target_components: Components of the policy observation the decoded targets fill (in segment
            order; their total size must be the planner's ``output_size``).
        planner_gate_group: Observation group of shape (N, 1): 1 = use the planner's targets, 0 = keep the env's.
        planner_target_noise: Half-width (raw units) of uniform noise added to the planner's targets before they
            enter the policy observation, like the env's observation noise on its own targets; 0 for none.
        planner_positions_feedback_key: Key of the decoded targets (N, Q, 3) in :meth:`get_policy_feedback`.
        planner_occupancy_feedback_key: Key of the occupancy mask (N, Q), as float, in :meth:`get_policy_feedback`.
        planner_samples_key: Key of the labeled samples in the step ``infos`` (dict with ``PLANNER_SAMPLE_KEYS``).
        planner_optimizer_class_name: ``torch.optim`` class.
        planner_optimizer_kwargs: Its arguments (default ``{"lr": 1e-4}``).
        planner_max_grad_norm: Gradient-norm clip of the planner; None for none.
        planner_num_updates: Optimizer steps per iteration (after the base algorithm's update).
        planner_warmup_iterations: The planner does not train before this training iteration (the replay fills).
        planner_init_updates: If > 0, the first iteration the planner trains takes this many optimizer steps instead
            of ``planner_num_updates`` (once per run; checkpointed, so resuming does not repeat it).
        planner_batch_size: Replay samples per optimizer step.
        planner_accumulation_steps: Sub-batches the batch is split into, gradients accumulated over them.
        planner_min_samples: Replay size from which the planner trains (on every rank).
        planner_replay_capacity: Replay buffer size (samples).
        planner_replay_num_partitions: None: one FIFO replay. Else a :class:`PartitionedReplayBuffer` with this many
            partitions of ``planner_replay_partition_capacity`` samples, sampled balanced over the partition groups;
            the env's samples then carry ``partition`` and ``group`` ids.
        planner_replay_partition_capacity: Samples per partition of the partitioned replay.
        planner_ref_replay_kwargs: None: the reference replay follows ``planner_replay_capacity`` /
            ``planner_replay_num_partitions``. Else the constructor arguments of the reference replay, besides
            ``specs`` / ``device``, plus ``eviction``: ``"episodic_quality"`` for an
            :class:`EpisodicQualityReplayBuffer`, ``"fifo"`` (default) or ``"quality"`` for a
            :class:`PartitionedReplayBuffer`. Exclusive with ``planner_replay_num_partitions``.
        planner_goal_replay_kwargs: None: no goal replay. Else a second replay, built like
            ``planner_ref_replay_kwargs`` (default ``eviction="quality"``); the env's samples then carry
            ``buffer_id`` (0 = reference, 1 = goal) and the keys the two replays need.
        planner_replay_device: Device of the replay buffer; None = the algorithm's device.
        planner_replay_checkpoint: ``"latest"``: the replay is written to ``planner_replay_latest.pt`` beside the
            checkpoints, overwritten at every save, and restored when it belongs to the loaded checkpoint;
            ``"every"``: inside every checkpoint; ``"none"``: not saved.
    """

    REPLAY_FILE = "planner_replay_latest.pt"

    def __init__(
        self,
        *args,
        planner_class_name: str = "AttentionContactPlanner",
        planner_kwargs: dict | None = None,
        planner_obs_group: str = "planner",
        planner_target_components: Sequence[str] = ("contact_targets",),
        planner_gate_group: str = "contact_source",
        planner_target_noise: float = 0.0,
        planner_positions_feedback_key: str = "planned_contacts",
        planner_occupancy_feedback_key: str = "planned_occupancy",
        planner_samples_key: str = "planner_samples",
        planner_optimizer_class_name: str = "Adam",
        planner_optimizer_kwargs: dict | None = None,
        planner_max_grad_norm: float | None = None,
        planner_num_updates: int = 10,
        planner_warmup_iterations: int = 0,
        planner_init_updates: int = 0,
        planner_batch_size: int = 4096,
        planner_accumulation_steps: int = 8,
        planner_min_samples: int = 1000,
        planner_replay_capacity: int = 100_000,
        planner_replay_num_partitions: int | None = None,
        planner_replay_partition_capacity: int = 2000,
        planner_ref_replay_kwargs: dict | None = None,
        planner_goal_replay_kwargs: dict | None = None,
        planner_critic_targets: list[tuple[str, Sequence[str]]] | None = None,
        planner_replay_device: str | None = None,
        planner_replay_checkpoint: str = "latest",
        **kwargs,
    ):
        # the base algorithm only warns on unknown arguments; a planner option with a typo must fail
        accepted = inspect.signature(super().__init__).parameters
        named = {n for n, p in accepted.items() if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
        unknown = sorted(set(kwargs) - named)
        if unknown:
            raise TypeError(f"{type(self).__name__} got unknown arguments: {unknown}")
        super().__init__(*args, **kwargs)
        if planner_batch_size % planner_accumulation_steps != 0:
            raise ValueError("planner_batch_size must be divisible by planner_accumulation_steps")
        if planner_ref_replay_kwargs is not None and planner_replay_num_partitions is not None:
            raise ValueError("planner_ref_replay_kwargs and planner_replay_num_partitions are exclusive")
        if planner_warmup_iterations < 0 or planner_init_updates < 0:
            raise ValueError("planner_warmup_iterations and planner_init_updates must be non-negative")
        if planner_replay_checkpoint not in ("latest", "every", "none"):
            raise ValueError(
                f"planner_replay_checkpoint must be 'latest', 'every' or 'none', got {planner_replay_checkpoint!r}"
            )
        self.planner_class_name = planner_class_name
        self.planner_kwargs = dict(planner_kwargs or {})
        self.planner_obs_group = planner_obs_group
        self.planner_target_components = list(planner_target_components)
        self.planner_gate_group = planner_gate_group
        self.planner_target_noise = float(planner_target_noise)
        self.planner_positions_feedback_key = planner_positions_feedback_key
        self.planner_occupancy_feedback_key = planner_occupancy_feedback_key
        self.planner_samples_key = planner_samples_key
        self.planner_optimizer_class_name = planner_optimizer_class_name
        self.planner_optimizer_kwargs = dict(planner_optimizer_kwargs or {"lr": 1e-4})
        self.planner_max_grad_norm = planner_max_grad_norm
        self.planner_num_updates = int(planner_num_updates)
        self.planner_warmup_iterations = int(planner_warmup_iterations)
        self.planner_init_updates = int(planner_init_updates)
        self.planner_batch_size = int(planner_batch_size)
        self.planner_accumulation_steps = int(planner_accumulation_steps)
        self.planner_min_samples = int(planner_min_samples)
        self.planner_replay_capacity = int(planner_replay_capacity)
        self.planner_replay_num_partitions = planner_replay_num_partitions
        self.planner_replay_partition_capacity = int(planner_replay_partition_capacity)
        self.planner_ref_replay_kwargs = (
            dict(planner_ref_replay_kwargs) if planner_ref_replay_kwargs is not None else None
        )
        self.planner_goal_replay_kwargs = (
            dict(planner_goal_replay_kwargs) if planner_goal_replay_kwargs is not None else None
        )
        self.planner_critic_targets = list(planner_critic_targets) if planner_critic_targets else []
        self.planner_replay_device = planner_replay_device if planner_replay_device is not None else self.device
        self.planner_replay_checkpoint = planner_replay_checkpoint
        self.policy_normalizer: EmpiricalNormalization | None = None
        self._group_normalizers: dict[str, EmpiricalNormalization] = {}
        self._critic_target_indices: dict[str, torch.Tensor] = {}
        # "ref" and, with planner_goal_replay_kwargs, "goal"; built in init_storage
        self._planner_replays: dict[str, ReplayBuffer] = {}
        self._planner_replay_specs: dict[str, TensorSpec] = {}
        self._policy_feedback: dict[str, torch.Tensor] | None = None
        self._planner_samples_this_iteration: dict[str, int] = defaultdict(int)
        # samples ever added; pairs a checkpoint with its replay sidecar
        self._planner_samples_total = 0
        # whether the planner_init_updates burst has run
        self._planner_initialized = False

    @property
    def planner_replay(self) -> ReplayBuffer:
        return self._planner_replays["ref"]

    @property
    def planner_goal_replay(self) -> ReplayBuffer | None:
        return self._planner_replays.get("goal")

    def set_normalizers(self, normalizers: dict[str, nn.Module]) -> None:
        """Runner hook: the policy normalizer scales the planner's targets like the env's."""
        if hasattr(super(), "set_normalizers"):
            super().set_normalizers(normalizers)  # type: ignore
        if self.planner_obs_group in normalizers:
            raise ValueError(
                f"observation group {self.planner_obs_group!r} must not be normalized by the runner: the planner"
                " decodes observed terrain points in meters and normalizes its context itself"
            )
        normalizer = normalizers.get("policy")
        if normalizer is not None and not isinstance(normalizer, EmpiricalNormalization):
            raise TypeError(f"the policy normalizer must be an EmpiricalNormalization, got {type(normalizer).__name__}")
        self.policy_normalizer = normalizer
        self._group_normalizers = {k: v for k, v in normalizers.items() if isinstance(v, EmpiricalNormalization)}

    def init_storage(self, num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards=1):
        super().init_storage(num_envs, num_transitions_per_env, obs_format, num_actions, num_rewards)
        for group in (self.planner_obs_group, self.planner_gate_group):
            if group not in obs_format:
                raise KeyError(f"observation group {group!r} is missing; groups: {list(obs_format)}")
        if get_subobs_size(obs_format[self.planner_gate_group]) != 1:
            raise ValueError(
                f"{self.planner_gate_group!r} must have one value per env, got {obs_format[self.planner_gate_group]}"
            )
        if ":" in self.planner_class_name:
            module_name, class_name = self.planner_class_name.split(":")
            planner_class = getattr(importlib.import_module(module_name), class_name)
        else:
            planner_class = getattr(instinct_modules, self.planner_class_name)
        self.planner: ContactPlanner = planner_class(
            input_segments=obs_format[self.planner_obs_group], **self.planner_kwargs
        ).to(self.device)
        policy_segments = obs_format["policy"]
        missing = [c for c in self.planner_target_components if c not in policy_segments]
        if missing:
            raise KeyError(f"planner target components {missing} are not in the policy observation")
        self._target_index = get_subobs_indexing_by_components(policy_segments, self.planner_target_components).to(
            self.device
        )
        if self._target_index.numel() != self.planner.output_size:
            raise ValueError(
                f"the planner outputs {self.planner.output_size} values, the target components"
                f" {self.planner_target_components} hold {self._target_index.numel()}"
            )
        self.planner_optimizer = getattr(optim, self.planner_optimizer_class_name)(
            self.planner.parameters(), **self.planner_optimizer_kwargs
        )
        num_bodies = self.planner.num_bodies
        self._planner_replay_specs = {
            "planner_obs": TensorSpec((int(get_subobs_size(obs_format[self.planner_obs_group])),)),
            "target_pos": TensorSpec((num_bodies, 3)),
            "target_valid": TensorSpec((num_bodies,), torch.bool),
        }
        names = ("ref", "goal") if self.planner_goal_replay_kwargs is not None else ("ref",)
        self._planner_replays = {name: self._make_replay(name) for name in names}
        self._critic_target_indices = {}
        for group_name, components in self.planner_critic_targets:
            idx = get_subobs_indexing_by_components(obs_format[group_name], list(components)).to(self.device)
            if idx.numel() != self.planner.output_size:
                raise ValueError(
                    f"planner_critic_targets {group_name}:{components} has {idx.numel()} elements,"
                    f" expected {self.planner.output_size}"
                )
            self._critic_target_indices[group_name] = idx

    def _make_replay(self, name: str) -> ReplayBuffer:
        """A fresh, empty ``"ref"`` or ``"goal"`` replay as configured."""
        specs, device = self._planner_replay_specs, self.planner_replay_device
        if name == "ref" and self.planner_ref_replay_kwargs is None:
            if self.planner_replay_num_partitions is None:
                return FifoReplayBuffer(self.planner_replay_capacity, specs, device=device)
            return PartitionedReplayBuffer(
                self.planner_replay_num_partitions, self.planner_replay_partition_capacity, specs, device=device
            )
        kwargs = dict(self.planner_ref_replay_kwargs if name == "ref" else self.planner_goal_replay_kwargs)
        eviction = kwargs.pop("eviction", "fifo" if name == "ref" else "quality")
        if eviction == "episodic_quality":
            return EpisodicQualityReplayBuffer(specs=specs, device=device, **kwargs)
        return PartitionedReplayBuffer(specs=specs, device=device, eviction=eviction, **kwargs)

    def _inject_critic_targets(
        self, extra_obs: dict[str, torch.Tensor], positions: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if not self._critic_target_indices:
            return extra_obs
        raw_targets = positions.reshape(positions.shape[0], -1)
        patched = dict(extra_obs)
        for group_name, idx in self._critic_target_indices.items():
            if group_name not in patched:
                continue
            t = raw_targets
            norm = self._group_normalizers.get(group_name)
            if norm is not None:
                t = (t - norm.mean[idx]) / (norm.std[idx] + norm.eps)
            buf = patched[group_name].clone()
            buf[:, idx] = t
            patched[group_name] = buf
        return patched

    def act(self, obs, extra_obs):
        composed = self.compose_policy_obs(obs, extra_obs, target_noise=True)
        patched_extra = self._inject_critic_targets(
            extra_obs, self._policy_feedback[self.planner_positions_feedback_key]
        )
        return super().act(composed, patched_extra)

    def compute_returns(self, last_extra_obs: dict[str, torch.Tensor]):
        if self._critic_target_indices:
            with torch.no_grad():
                positions, _ = self.planner.predict(last_extra_obs[self.planner_obs_group])
            last_extra_obs = self._inject_critic_targets(last_extra_obs, positions)
        return super().compute_returns(last_extra_obs)

    def compose_policy_obs(self, obs, extra_obs, target_noise: bool) -> torch.Tensor:
        """The (normalized) policy obs with the planner's targets in the target slot where the gate is set.

        Also records the planner's decoded targets for :meth:`get_policy_feedback`. ``target_noise`` adds
        ``planner_target_noise`` (training); playback and evaluation pass False.
        """
        gate = extra_obs[self.planner_gate_group]
        with torch.no_grad():
            positions, occupied = self.planner.predict(extra_obs[self.planner_obs_group])
        self._policy_feedback = {
            self.planner_positions_feedback_key: positions,
            self.planner_occupancy_feedback_key: occupied.float(),
        }
        targets = positions.reshape(positions.shape[0], -1)
        if target_noise and self.planner_target_noise > 0.0:
            targets = targets + (2.0 * torch.rand_like(targets) - 1.0) * self.planner_target_noise
        if self.policy_normalizer is not None:
            index = self._target_index
            targets = (targets - self.policy_normalizer.mean[index]) / (
                self.policy_normalizer.std[index] + self.policy_normalizer.eps
            )
        composed = obs.clone()
        composed[:, self._target_index] = torch.where(gate > 0.5, targets, obs[:, self._target_index])
        return composed

    def get_policy_feedback(self) -> dict[str, torch.Tensor]:
        """Runner hook (sent to the env before its step): the planner's decoded targets of the last ``act``."""
        if self._policy_feedback is None:
            raise RuntimeError("get_policy_feedback() called before act()")
        return self._policy_feedback

    def process_env_step(self, rewards, dones, infos, next_obs, next_extra_obs):
        samples = infos.pop(self.planner_samples_key)
        if "goal" in self._planner_replays and "buffer_id" in samples:
            buffer_id = samples["buffer_id"]
            if buffer_id.shape[0] == 0:
                routed = {name: None for name in self._planner_replays}
            else:
                routed = {name: buffer_id == i for i, name in REPLAY_OF_BUFFER_ID.items()}
                if not bool(torch.stack(list(routed.values())).any(0).all()):
                    raise ValueError(f"buffer_id must be in {sorted(REPLAY_OF_BUFFER_ID)}")
        else:
            routed = {"ref": None}  # every sample goes to the reference replay
        for name, mask in routed.items():
            replay = self._planner_replays[name]
            keys = PLANNER_SAMPLE_KEYS + replay.extra_keys
            added = replay.add({k: samples[k] if mask is None else samples[k][mask] for k in keys})
            self._planner_samples_this_iteration[name] += added
            self._planner_samples_total += added
        super().process_env_step(rewards, dones, infos, next_obs, next_extra_obs)

    def _planner_ready(self) -> bool:
        total = sum(len(replay) for replay in self._planner_replays.values())
        size = torch.tensor(total, device=self.device)
        if dist.is_initialized():
            dist.all_reduce(size, op=dist.ReduceOp.MIN)
        return int(size) >= self.planner_min_samples

    def _sample_planner_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        n_ref = len(self.planner_replay)
        n_goal = len(self.planner_goal_replay) if self.planner_goal_replay is not None else 0
        if n_goal == 0:
            return self.planner_replay.sample(batch_size)
        if n_ref == 0:
            return self.planner_goal_replay.sample(batch_size)
        b_goal = int(round(batch_size * n_goal / (n_ref + n_goal)))
        b_goal = max(1, min(batch_size - 1, b_goal))
        b_ref = batch_size - b_goal
        ref_b = self.planner_replay.sample(b_ref)
        goal_b = self.planner_goal_replay.sample(b_goal)
        combined = {k: torch.cat([ref_b[k], goal_b[k]], dim=0) for k in ref_b}
        perm = torch.randperm(batch_size, device=next(iter(combined.values())).device)
        return {k: v[perm] for k, v in combined.items()}

    def update(self, *args, **kwargs):
        mean_losses, average_stats = super().update(*args, **kwargs)
        for name, replay in self._planner_replays.items():
            prefix = REPLAY_STAT_PREFIX[name]
            average_stats[f"{prefix}_replay_size"] = torch.tensor(float(len(replay)))
            average_stats[f"{prefix}_samples_added"] = torch.tensor(float(self._planner_samples_this_iteration[name]))
            if hasattr(replay, "age_step"):
                replay.age_step()
        self._planner_samples_this_iteration.clear()
        if self.current_learning_iteration < self.planner_warmup_iterations or not self._planner_ready():
            return mean_losses, average_stats
        if self.planner_init_updates > 0 and not self._planner_initialized:
            num_updates = self.planner_init_updates
            self._planner_initialized = True
        else:
            num_updates = self.planner_num_updates
        if num_updates == 0:
            return mean_losses, average_stats

        self.planner.train()
        sums = defaultdict(float)
        sub_batch = self.planner_batch_size // self.planner_accumulation_steps
        for _ in range(num_updates):
            batch = self._sample_planner_batch(self.planner_batch_size)
            batch = {k: v.to(self.device) for k, v in batch.items()}
            self.planner_optimizer.zero_grad()
            for start in range(0, self.planner_batch_size, sub_batch):
                part = {k: v[start : start + sub_batch] for k, v in batch.items()}
                losses, stats = self.planner.compute_loss(part["planner_obs"], part["target_pos"], part["target_valid"])
                (losses["loss"] / self.planner_accumulation_steps).backward()
                for k, v in {**losses, **stats}.items():
                    sums[k] += v.detach() / self.planner_accumulation_steps
            self._planner_gradient_step(sums)
            if self.planner.context_normalizer is not None and dist.is_initialized():
                self.planner.context_normalizer.sync_across_processes()
        for k, v in sums.items():
            target = average_stats if k in ("top1_error", "occupancy_accuracy", "grad_norm") else mean_losses
            target[f"planner_{k}"] = v / num_updates
        return mean_losses, average_stats

    def _planner_gradient_step(self, sums: dict) -> None:
        if dist.is_initialized():
            world_size = dist.get_world_size()
            for param in self.planner.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
                    param.grad.data /= world_size
        if self.planner_max_grad_norm is not None:
            sums["grad_norm"] += nn.utils.clip_grad_norm_(
                self.planner.parameters(), self.planner_max_grad_norm
            ).detach()
        self.planner_optimizer.step()

    def distributed_data_parallel(self):
        super().distributed_data_parallel()
        for param in self.planner.parameters():
            dist.broadcast(param.data, src=0)
        if self.planner.context_normalizer is not None:
            self.planner.context_normalizer.init_broadcast()

    def state_dict(self):
        state_dict = super().state_dict()
        state_dict["planner_state_dict"] = self.planner.state_dict()
        state_dict["planner_optimizer_state_dict"] = self.planner_optimizer.state_dict()
        state_dict["planner_replay_samples_total"] = self._planner_samples_total
        # only written when used, so checkpoints of the default options keep their entries
        # (ckpt_manipulator.add_missing_algorithm_state treats a new entry as a new stage)
        if self.planner_init_updates > 0:
            state_dict["planner_initialized"] = self._planner_initialized
        if self.planner_replay_checkpoint == "every":
            state_dict["planner_replay_state_dict"] = self.planner_replay.state_dict()
            if self.planner_goal_replay is not None:
                state_dict["planner_goal_replay_state_dict"] = self.planner_goal_replay.state_dict()
        return state_dict

    def _load_replays_tolerant(self, container: dict, keys: Sequence[tuple[str, str]], source: str) -> None:
        """Restore named replays from ``container``; type/capacity mismatches warn and leave the buffer empty."""
        for name, key in keys:
            if name not in self._planner_replays or key not in container:
                continue
            try:
                self._planner_replays[name].load_state_dict(container[key])
            except (ValueError, KeyError) as error:
                print(f"[PlannerAlgoMixin] {source}: the {name!r} replay does not fit ({error}); starting it empty")
                self._planner_replays[name] = self._make_replay(name)  # a failed load may have written part of it

    def load_state_dict(self, state_dict):
        missing = [k for k in ("planner_state_dict", "planner_optimizer_state_dict") if k not in state_dict]
        if missing:
            raise KeyError(
                f"the checkpoint has no {missing}; to start from a checkpoint without a planner, load it with the"
                " runner option ckpt_manipulator='add_missing_algorithm_state'"
            )
        super().load_state_dict(state_dict)
        self.planner.load_state_dict(state_dict["planner_state_dict"])
        self.planner_optimizer.load_state_dict(state_dict["planner_optimizer_state_dict"])
        self._planner_samples_total = int(state_dict.get("planner_replay_samples_total", 0))
        # any checkpoint with planner_state_dict already had a trained planner unless explicitly marked False
        # (e.g. a Stage-1 -> Stage-2 transition via add_missing_algorithm_state or a pre-warmup checkpoint)
        self._planner_initialized = bool(state_dict.get("planner_initialized", True))
        self._load_replays_tolerant(
            state_dict,
            (("ref", "planner_replay_state_dict"), ("goal", "planner_goal_replay_state_dict")),
            source="checkpoint",
        )

    def save_auxiliary(self, directory: str) -> None:
        """Runner hook after each checkpoint: write the replay to ``planner_replay_latest.pt`` (``"latest"`` mode),
        through a temporary file so a failed write never replaces the last good one."""
        if hasattr(super(), "save_auxiliary"):
            super().save_auxiliary(directory)  # type: ignore
        if self.planner_replay_checkpoint != "latest":
            return
        path = os.path.join(directory, self.REPLAY_FILE)
        state = {"samples_total": self._planner_samples_total, "replay_state_dict": self.planner_replay.state_dict()}
        if self.planner_goal_replay is not None:
            state["goal_replay_state_dict"] = self.planner_goal_replay.state_dict()
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load_auxiliary(self, directory: str, state: dict) -> None:
        """Runner hook after loading: restore the replay sidecar if it was written with this checkpoint.

        A replay the sidecar does not fit (e.g. a stage-2 sidecar for a stage-3 replay of another type or capacity)
        starts empty, with a warning."""
        if hasattr(super(), "load_auxiliary"):
            super().load_auxiliary(directory, state)  # type: ignore
        path = os.path.join(directory, self.REPLAY_FILE)
        if self.planner_replay_checkpoint != "latest" or not os.path.exists(path):
            return
        saved = torch.load(path, weights_only=True, map_location=self.planner_replay.device)
        if int(saved["samples_total"]) != int(state.get("planner_replay_samples_total", -1)):
            print(f"[PlannerAlgoMixin] {path} does not belong to the loaded checkpoint; starting with an empty replay")
            return
        self._load_replays_tolerant(
            saved,
            (("ref", "replay_state_dict"), ("goal", "goal_replay_state_dict")),
            source=path,
        )

    def export_as_onnx(self, obs: torch.Tensor, extra_obs: dict[str, torch.Tensor], export_dir: str) -> None:
        """Runner hook: the actor files as usual, plus ``planner.onnx`` (input: the flat planner observation)."""
        self.actor_critic.export_as_onnx(obs, export_dir)
        self.planner.export_as_onnx(extra_obs[self.planner_obs_group][:1], export_dir)


class ContactPlannerPPO(PlannerAlgoMixin, PPO):
    pass
