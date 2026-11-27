"""Ring-buffer replay storage for model-based algorithms.

Stores a rolling window of transitions, indexed by ``(time, env)``, and serves two kinds of batches:

* :meth:`ReplayStorage.sample_windows` -- short contiguous windows, for fitting a world model.
* :meth:`ReplayStorage.sample_starts` -- single start states (with just enough history rebuilt from the
  ring), for imagining rollouts from.

The storage is generic: the caller declares which tensors to keep with ``TensorSpec`` entries, so the
same class serves a dynamics-model fit (state/action/context) and anything else that needs raw
transitions.

:class:`FifoReplayBuffer`, :class:`PartitionedReplayBuffer` and :class:`EpisodicQualityReplayBuffer` (at the end) keep
independent samples instead of steps, e.g. supervised targets.

Design notes:

* Allocation is ``(capacity_per_env, num_envs, *feature)``; the newest step overwrites the oldest. A
  per-env ``episode_step`` tensor is required so that windows never cross an episode boundary.
* Windows are masked rather than dropped: a window that runs into an episode start is returned with a
  mask so the caller can ignore the invalid steps, which keeps batch shapes static (important for
  compile and for deterministic tests).
* Only tensors and ints are exposed through ``state_dict()`` so checkpoints load with
  ``weights_only=True``.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from instinct_rl.utils.buffer import buffer_method


@dataclass
class TensorSpec:
    """Shape and dtype of one stored tensor (per step, per env)."""

    shape: tuple = field(default_factory=tuple)
    dtype: torch.dtype = torch.float32


class ReplayStorage:
    """Time x env ring buffer over a fixed set of named tensors.

    Args:
        num_envs: Number of parallel environments.
        capacity_per_env: Ring length per environment.
        specs: ``{name: TensorSpec}`` for every stored tensor. Each tensor is stored as
            ``(capacity, num_envs, *spec.shape)``.
        episode_key: Name of the tensor that identifies a step's index within its episode. Used to
            keep sampled windows inside one episode. Must be in ``specs`` and must be an integer dtype.
        storage_dtype: If given, floating tensors are stored in this dtype (e.g. ``torch.bfloat16`` to
            halve memory); they are cast back to float32 when sampled.
        device: Device of the storage. ``"cpu"`` keeps GPU memory free.
    """

    def __init__(
        self,
        num_envs: int,
        capacity_per_env: int,
        specs: dict[str, TensorSpec],
        episode_key: str = "episode_step",
        storage_dtype: torch.dtype | None = None,
        device: str | torch.device = "cpu",
    ):
        if episode_key not in specs:
            raise ValueError(f"episode_key {episode_key!r} must be one of the stored specs: {sorted(specs)}")
        if not str(specs[episode_key].dtype).startswith("torch.int"):
            raise ValueError(f"{episode_key!r} must have an integer dtype, got {specs[episode_key].dtype}")
        if num_envs <= 0 or capacity_per_env <= 0:
            raise ValueError("num_envs and capacity_per_env must be positive")

        self.num_envs = int(num_envs)
        self.capacity_per_env = int(capacity_per_env)
        self.episode_key = episode_key
        self.device = torch.device(device)
        self.storage_dtype = storage_dtype
        self.specs = dict(specs)

        self._buffers: dict[str, torch.Tensor] = {}
        for name, spec in self.specs.items():
            dtype = spec.dtype
            if storage_dtype is not None and dtype.is_floating_point:
                dtype = storage_dtype
            self._buffers[name] = torch.zeros(
                self.capacity_per_env, self.num_envs, *spec.shape, dtype=dtype, device=self.device
            )

        # ring cursor: index of the newest step; number of steps written so far
        self._cursor = 0
        self._filled = 0
        # Per-row (min, max) over the envs, for the keys ``observed_range`` has been asked about. Kept up
        # to date on every ``add`` so the range costs ``capacity`` rows, not a copy of the whole buffer.
        self._row_range: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    # ------------------------------------------------------------------ writing

    def add(self, step: dict[str, torch.Tensor]) -> None:
        """Append one step for every env.

        Args:
            step: ``{name: (num_envs, *spec.shape)}`` for every stored tensor.
        """
        for name, buffer in self._buffers.items():
            if name not in step:
                raise KeyError(f"missing tensor {name!r} in the step; expected {sorted(self.specs)}")
            value = step[name]
            if value.shape[0] != self.num_envs:
                raise ValueError(f"{name!r}: expected {self.num_envs} envs on dim 0, got {value.shape[0]}")
            buffer[self._cursor].copy_(value.to(dtype=buffer.dtype, device=buffer.device))
            if name in self._row_range:
                row_min, row_max = self._row_range[name]
                row_min[self._cursor].copy_(buffer[self._cursor].amin(dim=0))
                row_max[self._cursor].copy_(buffer[self._cursor].amax(dim=0))

        self._cursor = (self._cursor + 1) % self.capacity_per_env
        self._filled = min(self._filled + 1, self.capacity_per_env)

    def __len__(self) -> int:
        """Number of steps currently stored per env."""
        return self._filled

    def ready(self, min_size: int) -> bool:
        return self._filled >= min_size

    # ------------------------------------------------------------------ sampling

    def _sample_valid_starts(
        self,
        batch_size: int,
        length: int,
        generator: torch.Generator | None,
        require_contiguous: bool,
    ) -> torch.Tensor:
        """Return ring indices of window starts, shape ``(batch_size,)``.

        A start is valid when the whole window lies inside the buffer and (if ``require_contiguous``)
        inside a single episode.
        """
        if self._filled < length:
            raise RuntimeError(f"replay holds {self._filled} steps, cannot sample windows of length {length}")

        # Draw from the written region only: a start ``age`` steps after the oldest written row keeps the
        # whole window written as long as ``age + length - 1 < filled``. Sampling the whole ring would waste
        # nearly every candidate while the buffer is still filling.
        lowest = self._cursor - self._filled
        span = self._filled - length + 1
        offsets = torch.arange(length)
        if require_contiguous:
            # Without a per-sample environment the window is checked on the row-wise maximum of the step
            # counter over environments; per-environment validity is the returned mask.
            episode = self._buffers[self.episode_key].reshape(self.capacity_per_env, self.num_envs, -1)[..., 0]
            row_max = episode.amax(dim=1).cpu()
        starts, have = [], 0
        for _ in range(20):
            cand = (
                lowest + torch.randint(0, span, (max(2 * batch_size, 64),), generator=generator)
            ) % self.capacity_per_env
            if require_contiguous:
                seq = row_max[(cand.unsqueeze(1) + offsets.unsqueeze(0)) % self.capacity_per_env]  # (C, L)
                cand = cand[(seq == seq[:, :1] + offsets.unsqueeze(0)).all(dim=1)]
            starts.append(cand)
            have += cand.numel()
            if have >= batch_size:
                break
        if have < batch_size:
            raise RuntimeError(
                "could not find enough valid window starts; the replay may be too fragmented by episode "
                "resets for the requested window length"
            )
        return torch.cat(starts)[:batch_size].long()

    def _gather_window(
        self,
        starts: torch.Tensor,
        length: int,
        keys: Sequence[str],
        env_ids: torch.Tensor | None = None,
    ):
        """Gather windows, plus a per-start validity mask.

        Args:
            starts: ``(B,)`` ring indices of the window starts.
            length: Window length.
            keys: Tensors to gather.
            env_ids: ``(B,)`` environment per start. When given, only that environment is read; when
                None, every environment is gathered, which costs ``B * length * num_envs`` values and
                is only appropriate when the caller genuinely wants them all.

        Returns:
            ``(windows, mask)``: ``windows[k]`` is ``(B, length, num_envs, *spec)`` with the env axis, or
            ``(B, length, *spec)`` when ``env_ids`` selects one env per start. ``mask`` is
            ``(B, num_envs)`` or ``(B,)`` correspondingly; False means the window crosses an episode
            reset, so the caller should drop or down-weight that sample.
        """
        offsets = torch.arange(length)
        idx = (starts.unsqueeze(1) + offsets.unsqueeze(0)) % self.capacity_per_env  # (B, L)
        # Reading one env per start is what keeps this bounded: with every env the gather is
        # B * length * num_envs values, which is terabytes at a few thousand envs and is what killed
        # the process outright rather than raising.
        pick = None if env_ids is None else torch.as_tensor(env_ids).to(idx.device).view(-1, 1)
        wanted = list(dict.fromkeys(list(keys) + [self.episode_key]))
        out = {}
        for key in wanted:
            if key not in self._buffers:
                raise KeyError(f"unknown key {key!r}; stored: {sorted(self._buffers)}")
            buf = self._buffers[key]
            # Advanced indexing on dim 0 keeps the remaining dims: (B, L, num_envs, *spec), or
            # (B, L, *spec) when one env is picked per start.
            gathered = buf[idx] if pick is None else buf[idx, pick]
            if self.storage_dtype is not None and gathered.dtype != self.specs[key].dtype:
                gathered = gathered.to(self.specs[key].dtype)
            out[key] = gathered

        # Validity: episode_step must increment by exactly one across each window. Environments reset
        # independently, so a window contiguous for one env may straddle a reset for another.
        #
        # Gathered tensors carry an env axis only when every env was read: (B, L, num_envs, *spec).
        # Reducing spec dims away must never touch that env axis -- consuming it would compare env 0's
        # step counter against every env's, reporting every window as invalid.
        episode = out[self.episode_key]
        spec_ndim = len(self.specs[self.episode_key].shape)
        for _ in range(spec_ndim):
            episode = episode[..., 0]
        # ``episode`` is now (B, L) or (B, L, E); the offset grows along the *time* axis.
        offsets_ = offsets.to(episode.device)
        if episode.dim() == 3:
            expected = episode[:, :1] + offsets_.view(1, -1, 1)  # (B, L, E)
            mask = (episode == expected).all(dim=1)  # (B, E)
        else:
            expected = episode[:, :1] + offsets_.view(1, -1)  # (B, L)
            mask = (episode == expected).all(dim=1)  # (B,)

        return {k: out[k] for k in keys}, mask

    def sample_windows(
        self,
        batch_size: int,
        length: int,
        keys: Sequence[str],
        generator: torch.Generator | None = None,
        env_ids: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Sample contiguous windows for world-model fitting.

        Args:
            batch_size: Number of windows to draw.
            length: Window length in stored steps.
            keys: Tensors to gather.
            generator: Optional RNG for reproducibility.
            env_ids: One environment per sample. When given, the returned tensors drop the env axis
                and are shaped ``(B, length, *spec)``, with ``mask`` of shape ``(B,)``. When omitted,
                every environment is returned for each start, shaped
                ``(B, length, num_envs, *spec)``, with ``mask`` of shape ``(B, num_envs)``.

        Returns:
            ``(batch, mask)``.
        """
        # With one environment per sample the returned per-sample ``mask`` (or the caller's own step
        # counter check) decides validity, so starts need only lie in the written region.
        starts = self._sample_valid_starts(batch_size, length, generator, require_contiguous=env_ids is None)
        env_sel = None
        if env_ids is not None:
            env_sel = torch.as_tensor(env_ids) if not torch.is_tensor(env_ids) else env_ids
            if env_sel.numel() == 1:
                env_sel = env_sel.expand(batch_size)
        # The environment selection is pushed into the gather rather than applied afterwards: reading
        # all envs first is B * length * num_envs values and does not fit.
        return self._gather_window(starts, length, keys, env_ids=env_sel)

    def sample_starts(
        self,
        batch_size: int,
        keys: Sequence[str],
        generator: torch.Generator | None = None,
        history: int = 1,
    ) -> dict[str, torch.Tensor]:
        """Sample single start states, plus ``history - 1`` earlier frames per start.

        Returns:
            ``{key: (B, history, ...)}`` with the newest frame last. Frames older than the episode start
            are filled by repeating the oldest valid frame, so the shape is static; use the returned
            ``history_mask`` to ignore them.
        """
        if history < 1:
            raise ValueError("history must be >= 1")
        starts = self._sample_valid_starts(batch_size, history, generator, require_contiguous=False)
        # Pick the environment *before* gathering. Gathering every environment first costs
        # ``batch_size * history * num_envs`` values, which at a few thousand envs runs to hundreds of
        # gigabytes and takes the process down silently instead of raising.
        env_sel = torch.randint(0, self.num_envs, (batch_size,), generator=generator)
        windows, mask = self._gather_window(starts, history, list(keys) + [self.episode_key], env_ids=env_sel)
        out = {k: windows[k] for k in keys}
        out["history_mask"] = mask
        # which environment each start came from: callers that need per-env side data (e.g. the
        # reference window) align on this
        out["env_index"] = env_sel
        return out

    def observed_range(self, keys: Sequence[str]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Per-key ``(min, max)`` over the written region of the buffer.

        Buffers are ``(capacity_per_env, num_envs, *spec)``, so the reduction covers both time *and*
        environment: an imagined rollout may start from any env's state, so a single global bound is the
        only one a per-sample clamp can use.

        A learned dynamics model is only trustworthy near the states it was fit on; rolling it out past
        that range produces finite but meaningless numbers that a critic will happily extrapolate from.
        Callers clamp to these bounds so imagination stays within the data.

        Returns:
            ``{key: (min, max)}`` with each bound shaped like the spec (dim 0 is the time/env axis).
        """
        filled = self._filled
        if filled == 0:
            raise RuntimeError("cannot compute an observed range from an empty replay")
        out = {}
        # ring positions of the written steps
        idx = (self._cursor - filled + torch.arange(filled)) % self.capacity_per_env
        for key in keys:
            if key not in self._row_range:
                buf = self._buffers[key]
                self._row_range[key] = (buf.amin(dim=1), buf.amax(dim=1))  # (capacity, *spec)
            row_min, row_max = self._row_range[key]
            rows = idx.to(row_min.device)
            out[key] = (row_min[rows].amin(dim=0), row_max[rows].amax(dim=0))
        return out

    # ------------------------------------------------------------------ checkpointing

    def state_dict(self) -> dict[str, torch.Tensor | int]:
        state: dict[str, torch.Tensor | int] = {
            "cursor": int(self._cursor),
            "filled": int(self._filled),
            "num_envs": int(self.num_envs),
            "capacity_per_env": int(self.capacity_per_env),
        }
        for name, buffer in self._buffers.items():
            state[f"buffer/{name}"] = buffer
        return state

    def load_state_dict(self, state: dict) -> None:
        if int(state["num_envs"]) != self.num_envs or int(state["capacity_per_env"]) != self.capacity_per_env:
            raise ValueError(
                "replay buffer shape mismatch: checkpoint was "
                f"(num_envs={state['num_envs']}, capacity={state['capacity_per_env']}), "
                f"current is (num_envs={self.num_envs}, capacity={self.capacity_per_env})"
            )
        missing = [n for n in self._buffers if f"buffer/{n}" not in state]
        if missing:
            raise KeyError(f"checkpoint is missing replay buffers: {missing}")
        for name, buffer in self._buffers.items():
            saved = state[f"buffer/{name}"]
            if saved.shape != buffer.shape:
                raise ValueError(
                    f"replay buffer {name!r} shape mismatch: {tuple(saved.shape)} vs {tuple(buffer.shape)}"
                )
            buffer.copy_(saved.to(dtype=buffer.dtype, device=buffer.device))
        self._cursor = int(state["cursor"])
        self._filled = int(state["filled"])
        self._row_range.clear()

    def to(self, device: str | torch.device) -> "ReplayStorage":
        for name in self._buffers:
            self._buffers[name] = self._buffers[name].to(device)
        self._row_range.clear()
        self.device = torch.device(device)
        return self

    def extra_repr(self) -> str:
        return (
            f"num_envs={self.num_envs}, capacity_per_env={self.capacity_per_env}, "
            f"filled={self._filled}, keys={sorted(self.specs)}"
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.extra_repr()})"


def _sample_balanced(
    filled: torch.Tensor, group: torch.Tensor, batch_size: int, generator: torch.Generator | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(partition, slot)`` indices ``(batch_size,)``: a group uniformly among the groups with stored samples, then a
    nonempty partition of it uniformly, then one of that partition's ``filled`` slots uniformly (with replacement)."""
    device = filled.device
    nonempty = (filled > 0).nonzero().squeeze(-1)
    if nonempty.numel() == 0:
        raise RuntimeError("cannot sample an empty replay buffer")
    groups, group_index = torch.unique(group[nonempty], return_inverse=True)
    # (groups, partitions) table of each group's nonempty partitions, padded
    per_group = torch.bincount(group_index, minlength=groups.numel())
    order = torch.sort(group_index, stable=True).indices
    start = torch.cumsum(per_group, 0) - per_group
    table = torch.zeros(groups.numel(), int(per_group.max()), dtype=torch.long, device=device)
    position = torch.arange(nonempty.numel(), device=device) - start[group_index[order]]
    table[group_index[order], position] = nonempty[order]
    uniform = torch.rand(batch_size, 3, generator=generator, device="cpu").to(device)
    chosen_group = (uniform[:, 0] * groups.numel()).long().clamp(max=groups.numel() - 1)
    chosen_slot = (uniform[:, 1] * per_group[chosen_group]).long().clamp(max=per_group[chosen_group] - 1)
    chosen_partition = table[chosen_group, chosen_slot]
    count = filled[chosen_partition]
    chosen_sample = (uniform[:, 2] * count).long().clamp(max=count - 1)
    return chosen_partition, chosen_sample


class FifoReplayBuffer:
    """Flat first-in-first-out buffer of independent samples, sampled uniformly.

    For supervision targets that arrive in variable-size batches (e.g. hindsight labels of finished episodes),
    unlike :class:`ReplayStorage`, which keeps whole ``(time, env)`` steps.

    Args:
        capacity: Maximum number of samples; the oldest are overwritten first.
        specs: ``{name: TensorSpec}`` of every stored tensor (per sample).
        device: Device of the storage.
    """

    def __init__(self, capacity: int, specs: dict[str, TensorSpec], device: str | torch.device = "cpu"):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.specs = dict(specs)
        self.device = torch.device(device)
        self._buffers = {
            name: torch.zeros(self.capacity, *spec.shape, dtype=spec.dtype, device=self.device)
            for name, spec in self.specs.items()
        }
        self._cursor = 0  # next slot to write
        self._filled = 0
        #: keys ``add`` takes besides ``specs``
        self.extra_keys: tuple[str, ...] = ()

    def add(self, samples: dict[str, torch.Tensor]) -> int:
        """Append ``{name: (K, *spec.shape)}`` for every stored tensor; returns K. Of more than ``capacity``
        samples only the last ``capacity`` are kept."""
        if set(samples) != set(self.specs):
            raise KeyError(f"samples have keys {sorted(samples)}, expected {sorted(self.specs)}")
        num = None
        for name, spec in self.specs.items():
            value = samples[name]
            if tuple(value.shape[1:]) != tuple(spec.shape) or (num is not None and value.shape[0] != num):
                raise ValueError(f"{name!r}: got shape {tuple(value.shape)}, expected (K, *{tuple(spec.shape)})")
            num = value.shape[0]
        if num == 0:
            return 0
        keep = min(num, self.capacity)
        index = (self._cursor + torch.arange(keep, device=self.device)) % self.capacity
        for name, buffer in self._buffers.items():
            buffer[index] = samples[name][num - keep :].to(dtype=buffer.dtype, device=self.device)
        self._cursor = (self._cursor + keep) % self.capacity
        self._filled = min(self._filled + keep, self.capacity)
        return num

    def sample(self, batch_size: int, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        """``batch_size`` samples drawn uniformly with replacement."""
        if self._filled == 0:
            raise RuntimeError("cannot sample an empty replay buffer")
        index = torch.randint(self._filled, (batch_size,), generator=generator, device="cpu").to(self.device)
        return {name: buffer[index] for name, buffer in self._buffers.items()}

    def __len__(self) -> int:
        return self._filled

    def state_dict(self) -> dict[str, torch.Tensor | int]:
        state: dict[str, torch.Tensor | int] = {
            "cursor": int(self._cursor),
            "filled": int(self._filled),
            "capacity": int(self.capacity),
        }
        for name, buffer in self._buffers.items():
            state[f"buffer/{name}"] = buffer
        return state

    def load_state_dict(self, state: dict) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ValueError(f"replay capacity mismatch: checkpoint {state['capacity']}, current {self.capacity}")
        for name, buffer in self._buffers.items():
            saved = state[f"buffer/{name}"]
            if saved.shape != buffer.shape:
                raise ValueError(
                    f"replay buffer {name!r} shape mismatch: {tuple(saved.shape)} vs {tuple(buffer.shape)}"
                )
            buffer.copy_(saved.to(dtype=buffer.dtype, device=buffer.device))
        self._cursor = int(state["cursor"])
        self._filled = int(state["filled"])

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(capacity={self.capacity}, filled={self._filled}, keys={sorted(self.specs)})"


class PartitionedReplayBuffer:
    """Samples kept in one first-in-first-out ring per partition and drawn balanced over partition groups.

    For hindsight labels from many terrains (e.g. one partition per reference clip, grouped by terrain category): a
    common terrain cannot push the labels of a rare one out of the buffer, and every group is sampled equally often.
    ``sample`` draws a group uniformly among the groups with stored samples, then a partition of that group uniformly
    among its nonempty partitions, then a stored sample of that partition uniformly.

    Args:
        num_partitions: Number of partitions (ids ``0 .. num_partitions - 1``).
        capacity_per_partition: Samples kept per partition; the oldest are overwritten first.
        specs: ``{name: TensorSpec}`` of every stored tensor (per sample), without the partition keys.
        device: Device of the storage.

    ``add`` takes the stored tensors plus ``partition`` and ``group`` (``(K,)`` integer): a partition belongs to the
    group of its latest samples.
    """

    def __init__(
        self,
        num_partitions: int,
        capacity_per_partition: int,
        specs: dict[str, TensorSpec],
        device: str | torch.device = "cpu",
        eviction: str = "fifo",
    ):
        if num_partitions <= 0 or capacity_per_partition <= 0:
            raise ValueError("num_partitions and capacity_per_partition must be positive")
        if eviction not in ("fifo", "quality"):
            raise ValueError(f"eviction must be 'fifo' or 'quality', got {eviction!r}")
        self.num_partitions = int(num_partitions)
        self.capacity_per_partition = int(capacity_per_partition)
        self.specs = dict(specs)
        self.device = torch.device(device)
        self.eviction = eviction
        #: keys ``add`` takes besides ``specs``
        self.extra_keys: tuple[str, ...] = ("partition", "group") + (("quality",) if eviction == "quality" else ())
        shape = (self.num_partitions, self.capacity_per_partition)
        self._buffers = {
            name: torch.zeros(*shape, *spec.shape, dtype=spec.dtype, device=self.device)
            for name, spec in self.specs.items()
        }
        self._cursor = torch.zeros(self.num_partitions, dtype=torch.long, device=self.device)
        self._filled = torch.zeros(self.num_partitions, dtype=torch.long, device=self.device)
        self._group = torch.full((self.num_partitions,), -1, dtype=torch.long, device=self.device)
        self._quality = (
            torch.full(shape, -float("inf"), dtype=torch.float32, device=self.device)
            if self.eviction == "quality"
            else None
        )

    def add(self, samples: dict[str, torch.Tensor]) -> int:
        """Append ``{name: (K, *spec.shape)}`` plus ``partition`` / ``group`` ``(K,)`` (and ``quality`` ``(K,)``
        when ``eviction='quality'``); returns K."""
        expected = set(self.specs) | set(self.extra_keys)
        if set(samples) != expected:
            raise KeyError(f"samples have keys {sorted(samples)}, expected {sorted(expected)}")
        partition = samples["partition"].to(device=self.device, dtype=torch.long)
        group = samples["group"].to(device=self.device, dtype=torch.long)
        num = partition.shape[0]
        for name, spec in self.specs.items():
            value = samples[name]
            if tuple(value.shape) != (num, *spec.shape):
                raise ValueError(f"{name!r}: got shape {tuple(value.shape)}, expected ({num}, *{tuple(spec.shape)})")
        if num == 0:
            return 0
        if bool(((partition < 0) | (partition >= self.num_partitions)).any()):
            raise ValueError(f"partition ids must be in [0, {self.num_partitions})")
        if self.eviction == "quality":
            quality = samples["quality"].to(device=self.device, dtype=torch.float32)
            quality = torch.where(torch.isfinite(quality), quality, quality.new_tensor(-float("inf")))
            values = {
                name: samples[name].to(device=self.device, dtype=buffer.dtype) for name, buffer in self._buffers.items()
            }
            assert self._quality is not None
            for p_val in torch.unique(partition).tolist():
                p_mask = partition == p_val
                n_old = int(self._filled[p_val].item())
                n_new = int(p_mask.sum().item())
                q_all = torch.cat([self._quality[p_val, :n_old], quality[p_mask]], dim=0)
                q_all = torch.where(torch.isfinite(q_all), q_all, q_all.new_tensor(-float("inf")))
                keep_n = min(n_old + n_new, self.capacity_per_partition)
                top_q, top_idx = torch.topk(q_all, k=keep_n, largest=True, sorted=False)
                self._quality[p_val, :keep_n] = top_q
                if keep_n < self.capacity_per_partition:
                    self._quality[p_val, keep_n:] = -float("inf")
                for name, buffer in self._buffers.items():
                    combined = torch.cat([buffer[p_val, :n_old], values[name][p_mask]], dim=0)
                    buffer[p_val, :keep_n] = combined[top_idx]
                self._filled[p_val] = keep_n
                self._group[p_val] = group[p_mask][-1]
            return num
        # rank of each sample within its partition, in arrival order (stable sort keeps the order)
        order = torch.sort(partition, stable=True).indices
        sorted_partition = partition[order]
        counts = torch.bincount(partition, minlength=self.num_partitions)
        first = torch.cumsum(counts, 0) - counts
        rank = torch.empty_like(partition)
        rank[order] = torch.arange(num, device=self.device) - first[sorted_partition]
        # keep the last ``capacity`` samples of each partition
        keep = rank >= counts[partition] - self.capacity_per_partition
        kept_rank = rank - (counts[partition] - self.capacity_per_partition).clamp_min(0)
        slot = (self._cursor[partition] + kept_rank) % self.capacity_per_partition
        rows, cols = partition[keep], slot[keep]
        for name, buffer in self._buffers.items():
            buffer[rows, cols] = samples[name].to(device=self.device, dtype=buffer.dtype)[keep]
        written = counts.clamp(max=self.capacity_per_partition)
        self._cursor = (self._cursor + written) % self.capacity_per_partition
        self._filled = (self._filled + written).clamp(max=self.capacity_per_partition)
        self._group[partition] = group  # the last sample of a partition decides its group
        return num

    def sample(self, batch_size: int, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        """``batch_size`` samples, balanced over groups, then partitions, then stored samples (with replacement)."""
        partition, slot = _sample_balanced(self._filled, self._group, batch_size, generator)
        return {name: buffer[partition, slot] for name, buffer in self._buffers.items()}

    def __len__(self) -> int:
        return int(self._filled.sum())

    def state_dict(self) -> dict[str, torch.Tensor | int]:
        state: dict[str, torch.Tensor | int] = {
            "num_partitions": self.num_partitions,
            "capacity_per_partition": self.capacity_per_partition,
            "cursor": self._cursor,
            "filled": self._filled,
            "group": self._group,
        }
        if self._quality is not None:
            state["quality"] = self._quality
        for name, buffer in self._buffers.items():
            state[f"buffer/{name}"] = buffer
        return state

    def load_state_dict(self, state: dict) -> None:
        for key, value in (
            ("num_partitions", self.num_partitions),
            ("capacity_per_partition", self.capacity_per_partition),
        ):
            if int(state[key]) != value:
                raise ValueError(f"replay {key} mismatch: checkpoint {state[key]}, current {value}")
        for name, buffer in self._buffers.items():
            saved = state[f"buffer/{name}"]
            if saved.shape != buffer.shape:
                raise ValueError(
                    f"replay buffer {name!r} shape mismatch: {tuple(saved.shape)} vs {tuple(buffer.shape)}"
                )
            buffer.copy_(saved.to(dtype=buffer.dtype, device=buffer.device))
        for key in ("cursor", "filled", "group"):
            getattr(self, f"_{key}").copy_(state[key].to(self.device))
        if self._quality is not None:
            if "quality" in state:
                saved_q = state["quality"].to(dtype=self._quality.dtype, device=self.device)
                if saved_q.shape != self._quality.shape:
                    raise ValueError(
                        f"replay 'quality' shape mismatch: {tuple(saved_q.shape)} vs {tuple(self._quality.shape)}"
                    )
                self._quality.copy_(torch.where(torch.isfinite(saved_q), saved_q, saved_q.new_tensor(-float("inf"))))
            else:
                self._quality.fill_(-float("inf"))

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(num_partitions={self.num_partitions},"
            f" capacity_per_partition={self.capacity_per_partition}, filled={len(self)}, keys={sorted(self.specs)})"
        )


class EpisodicQualityReplayBuffer:
    """Whole episodes kept per partition by quality (higher is better), drawn balanced over partition groups.

    For hindsight labels whose episodes are scored (ACP stage 3: the negated mechanical work of the episode): every
    partition holds at most ``partition_capacity`` samples, made of whole episodes. ``add`` ranks the stored and the
    incoming episodes of a partition by quality and keeps the longest prefix of that ranking that fits, so an episode
    is never split and a stored episode never ranks below a dropped one. Ties keep the earlier episode (stored before
    incoming, incoming in arrival order). An incoming episode longer than ``partition_capacity`` keeps its first
    ``partition_capacity`` steps (in arrival order).

    ``age_step`` (once per training iteration) lowers every stored quality by ``|q| * quality_aging_rate +
    quality_aging_penalty``, whatever its sign, so old episodes eventually give way to new ones. ``sample`` is balanced
    like :class:`PartitionedReplayBuffer`: a group, then a nonempty partition of it, then a stored step, uniformly.

    Args:
        num_partitions: Number of partitions (ids ``0 .. num_partitions - 1``).
        partition_capacity: Samples kept per partition.
        specs: ``{name: TensorSpec}`` of every stored tensor (per sample), without the keys of ``extra_keys``.
        device: Device of the storage.
        quality_aging_rate: Relative quality decrease per ``age_step`` (>= 0).
        quality_aging_penalty: Absolute quality decrease per ``age_step`` (>= 0).

    ``add`` takes the stored tensors plus ``partition``, ``group``, ``episode_id`` (``(K,)`` integer) and ``quality``
    (``(K,)`` float, equal over the steps of an episode). An episode is identified by ``(partition, episode_id)``;
    adding an episode that is already stored in its partition is an error. A partition belongs to the group of its
    latest samples.
    """

    def __init__(
        self,
        num_partitions: int,
        partition_capacity: int,
        specs: dict[str, TensorSpec],
        *,
        device: str | torch.device = "cpu",
        quality_aging_rate: float = 0.0,
        quality_aging_penalty: float = 0.0,
    ):
        if num_partitions <= 0 or partition_capacity <= 0:
            raise ValueError("num_partitions and partition_capacity must be positive")
        if quality_aging_rate < 0.0 or quality_aging_penalty < 0.0:
            raise ValueError("quality_aging_rate and quality_aging_penalty must be non-negative")
        self.num_partitions = int(num_partitions)
        self.partition_capacity = int(partition_capacity)
        self.specs = dict(specs)
        self.device = torch.device(device)
        self.quality_aging_rate = float(quality_aging_rate)
        self.quality_aging_penalty = float(quality_aging_penalty)
        #: keys ``add`` takes besides ``specs``
        self.extra_keys: tuple[str, ...] = ("partition", "group", "quality", "episode_id")
        shape = (self.num_partitions, self.partition_capacity)
        self._buffers = {
            name: torch.zeros(*shape, *spec.shape, dtype=spec.dtype, device=self.device)
            for name, spec in self.specs.items()
        }
        # slots ``[0, filled)`` of a partition are used, whole episodes in rank order
        self._filled = torch.zeros(self.num_partitions, dtype=torch.long, device=self.device)
        self._group = torch.full((self.num_partitions,), -1, dtype=torch.long, device=self.device)
        self._quality = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self._episode = torch.full(shape, -1, dtype=torch.long, device=self.device)
        # added to incoming episode_ids so resuming with a fresh env counter never collides with stored episodes
        self._episode_id_offset: int = 0

    def add(self, samples: dict[str, torch.Tensor]) -> int:
        """Offer ``{name: (K, *spec.shape)}`` plus the ``extra_keys`` ``(K,)``; returns K (offered, not kept)."""
        expected = set(self.specs) | set(self.extra_keys)
        if set(samples) != expected:
            raise KeyError(f"samples have keys {sorted(samples)}, expected {sorted(expected)}")
        if samples["partition"].ndim != 1:
            raise ValueError(f"'partition': got shape {tuple(samples['partition'].shape)}, expected (K,)")
        num = samples["partition"].shape[0]
        for name, spec in self.specs.items():
            if tuple(samples[name].shape) != (num, *spec.shape):
                raise ValueError(
                    f"{name!r}: got shape {tuple(samples[name].shape)}, expected ({num}, *{tuple(spec.shape)})"
                )
        for name in self.extra_keys:
            if tuple(samples[name].shape) != (num,):
                raise ValueError(f"{name!r}: got shape {tuple(samples[name].shape)}, expected ({num},)")
        if num == 0:
            return 0
        partition = samples["partition"].to(device=self.device, dtype=torch.long)
        if bool(((partition < 0) | (partition >= self.num_partitions)).any()):
            raise ValueError(f"partition ids must be in [0, {self.num_partitions})")
        group = samples["group"].to(device=self.device, dtype=torch.long)
        quality = samples["quality"].to(device=self.device, dtype=torch.float32)
        episode = samples["episode_id"].to(device=self.device, dtype=torch.long)
        if bool((episode < 0).any()):
            raise ValueError("episode_id must be non-negative")
        if self._episode_id_offset > 0:
            episode = episode + self._episode_id_offset
        values = {
            name: samples[name].to(device=self.device, dtype=buffer.dtype) for name, buffer in self._buffers.items()
        }
        for p in torch.unique(partition).tolist():
            rows = (partition == p).nonzero().squeeze(-1)
            self._admit(p, {name: v[rows] for name, v in values.items()}, quality[rows], episode[rows])
            self._group[p] = group[rows[-1]]
        return num

    def _admit(
        self, p: int, new_values: dict[str, torch.Tensor], new_quality: torch.Tensor, new_episode: torch.Tensor
    ) -> None:
        """Rewrite partition ``p`` with the best ranked whole episodes, stored and new, that fit."""
        n_old = int(self._filled[p])
        old_episode = self._episode[p, :n_old]
        if bool(torch.isin(new_episode, old_episode).any()):
            repeated = torch.unique(new_episode[torch.isin(new_episode, old_episode)]).tolist()
            raise ValueError(f"partition {p}: episodes {repeated} are already stored; episode_id must be unique")
        episode = torch.cat([old_episode, new_episode])
        quality = torch.cat([self._quality[p, :n_old], new_quality])
        count = episode.numel()
        position = torch.arange(count, device=self.device)
        _, inverse = torch.unique(episode, return_inverse=True)
        num_episodes = int(inverse.max()) + 1
        first = torch.full((num_episodes,), count, dtype=torch.long, device=self.device)
        first = first.scatter_reduce(0, inverse, position, reduce="amin")
        episode_quality = quality[first]
        if not torch.equal(quality, episode_quality[inverse]):
            raise ValueError(f"partition {p}: quality must be the same for all steps of an episode")
        # step of each sample within its episode, in arrival order (stable sort keeps the order)
        order = torch.sort(inverse, stable=True).indices
        length = torch.bincount(inverse, minlength=num_episodes)
        start = torch.cumsum(length, 0) - length
        step = torch.empty_like(position)
        step[order] = position - start[inverse[order]]
        length = length.clamp(max=self.partition_capacity)  # an overlong episode keeps its first steps
        # rank: higher quality first, ties keep the earlier episode; keep the prefix that fits
        by_first = torch.argsort(first)
        ranked = by_first[torch.sort(episode_quality[by_first], descending=True, stable=True).indices]
        end = torch.cumsum(length[ranked], 0)
        fits = end <= self.partition_capacity
        kept = ranked[fits]
        offset = torch.full((num_episodes,), -1, dtype=torch.long, device=self.device)
        offset[kept] = (end - length[ranked])[fits]
        keep = (offset[inverse] >= 0) & (step < self.partition_capacity)
        slot = offset[inverse][keep] + step[keep]
        for name, buffer in self._buffers.items():
            combined = torch.cat([buffer[p, :n_old], new_values[name]])
            buffer[p, slot] = combined[keep]
        new_filled = slot.numel()
        self._quality[p, slot] = quality[keep]
        self._episode[p, slot] = episode[keep]
        if new_filled < n_old:
            self._quality[p, new_filled:n_old] = 0.0
            self._episode[p, new_filled:n_old] = -1
        self._filled[p] = new_filled

    def age_step(self) -> None:
        """Lower every stored quality by ``|q| * quality_aging_rate + quality_aging_penalty`` (once per iteration)."""
        if self.quality_aging_rate == 0.0 and self.quality_aging_penalty == 0.0:
            return
        valid = torch.arange(self.partition_capacity, device=self.device).unsqueeze(0) < self._filled.unsqueeze(1)
        delta = torch.full_like(self._quality, self.quality_aging_penalty)
        if self.quality_aging_rate > 0.0:
            delta.add_(self._quality.abs(), alpha=self.quality_aging_rate)
        self._quality.copy_(torch.where(valid, self._quality - delta, self._quality))

    def sample(self, batch_size: int, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        """``batch_size`` samples, balanced over groups, then partitions, then stored samples (with replacement)."""
        partition, slot = _sample_balanced(self._filled, self._group, batch_size, generator)
        return {name: buffer[partition, slot] for name, buffer in self._buffers.items()}

    def __len__(self) -> int:
        return int(self._filled.sum())

    def state_dict(self) -> dict[str, torch.Tensor | int]:
        state: dict[str, torch.Tensor | int] = {
            "num_partitions": self.num_partitions,
            "partition_capacity": self.partition_capacity,
            "episode_id_offset": int(self._episode_id_offset),
            "filled": self._filled,
            "group": self._group,
            "quality": self._quality,
            "episode": self._episode,
        }
        for name, buffer in self._buffers.items():
            state[f"buffer/{name}"] = buffer
        return state

    def load_state_dict(self, state: dict) -> None:
        """Restore a :meth:`state_dict`; everything is checked before anything is written."""
        for key, value in (("num_partitions", self.num_partitions), ("partition_capacity", self.partition_capacity)):
            if int(state[key]) != value:
                raise ValueError(f"replay {key} mismatch: checkpoint {state[key]}, current {value}")
        targets = {
            "filled": self._filled,
            "group": self._group,
            "quality": self._quality,
            "episode": self._episode,
            **{f"buffer/{name}": buffer for name, buffer in self._buffers.items()},
        }
        for key, target in targets.items():
            if tuple(state[key].shape) != tuple(target.shape):
                raise ValueError(f"replay {key!r} shape mismatch: {tuple(state[key].shape)} vs {tuple(target.shape)}")
        for key, target in targets.items():
            target.copy_(state[key].to(dtype=target.dtype, device=target.device))
        saved_offset = int(state.get("episode_id_offset", 0))
        valid = self._episode[self._episode >= 0]
        next_id = int(valid.max().item()) + 1 if valid.numel() > 0 else 0
        self._episode_id_offset = max(saved_offset, next_id)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(num_partitions={self.num_partitions},"
            f" partition_capacity={self.partition_capacity}, filled={len(self)}, keys={sorted(self.specs)})"
        )
