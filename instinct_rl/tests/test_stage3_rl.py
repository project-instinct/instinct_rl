"""Unit tests for the ACP stage-3 instinct_rl pieces (R1–R6 + D13).

Covers:
  R1: Multiple critics with distinct observation groups (``critic_obs_groups``).
  R2: Per-env value masks (``value_mask_group``): masked advantage normalization & masked value loss.
  R3: Per-critic fixed learning rates (``critic_learning_rates``), critic warmup actor mask
      (``critic_warmup_iterations``), and warmup value clipping control (``critic_value_clipping``).
  R4: ``PartitionedReplayBuffer(eviction="quality")`` eviction and ``state_dict`` round-trip.
  R5 + D13: Dual replay buffer routing (``buffer_id == 0/1``), proportional batch mixing, sidecar
      save/load, and ``planner_critic_targets`` injecting ``p_hat`` into ``critic_goal``.
  R6: ``ckpt_manipulator.add_goal_critic`` Stage-2 -> Stage-3 checkpoint transition & resume.

Run with ``python -m pytest instinct_rl/tests/test_stage3_rl.py`` (CPU only).
"""

import os
from collections import OrderedDict

import pytest
import torch

from instinct_rl.algorithms import ContactPlannerPPO, PPO
from instinct_rl.modules import ActorCritic, EmpiricalNormalization, MlpContactPlanner
from instinct_rl.runners import OnPolicyRunner
from instinct_rl.storage.replay_storage import (
    EpisodicQualityReplayBuffer,
    PartitionedReplayBuffer,
    TensorSpec,
)
from instinct_rl.tests.fake_env import FakeContactPlannerEnv
from instinct_rl.utils import ckpt_manipulator
from instinct_rl.utils.utils import get_obs_slice

SMALL_MLP = dict(hidden_sizes=(32, 32))
PLANNER_INPUTS = dict(points_xy_component="points_xy", points_z_component="points_z", context_components=["proprio"])


class FakeStage3Env(FakeContactPlannerEnv):
    """FakeContactPlannerEnv extended with a second critic group, env_type mask, and dual-buffer samples."""

    def __init__(self, num_envs=32, episode_length=8, seed=0):
        super().__init__(num_envs=num_envs, episode_length=episode_length, gate_probability=0.5, seed=seed)
        self.num_rewards = 2
        self._is_goal = torch.zeros(self.num_envs, dtype=torch.bool)
        self._is_goal[self.num_envs // 2 :] = True
        self._env_type = torch.zeros(self.num_envs, 2)
        self._env_type[~self._is_goal, 0] = 1.0
        self._env_type[self._is_goal, 1] = 1.0
        self._critic_goal_extra = 5

    def get_obs_format(self):
        fmt = super().get_obs_format()
        fmt["critic_goal"] = OrderedDict(
            {
                "proprio": (4,),
                "planned_contacts": (self.NUM_BODIES * 3,),
                "goal_extra": (self._critic_goal_extra,),
            }
        )
        fmt["env_type"] = OrderedDict({"mask": (2,)})
        return fmt

    def _obs_pack(self):
        pack = super()._obs_pack()
        # Deliberately fill planned_contacts with sentinel 99.0 to verify D13 overwrites it
        proprio = pack["policy"][:, :4]
        sentinel = torch.full((self.num_envs, self.NUM_BODIES * 3), 99.0)
        goal_extra = torch.randn(self.num_envs, self._critic_goal_extra, generator=self.generator)
        pack["critic_goal"] = torch.cat([proprio, sentinel, goal_extra], dim=-1)
        pack["env_type"] = self._env_type.clone()
        return pack

    def step(self, actions):
        obs, rewards, dones, extras = super().step(actions)
        # Produce 2-column rewards: col 0 for ref envs, col 1 for goal envs
        r1 = rewards.squeeze(-1)
        rewards_2 = torch.zeros(self.num_envs, 2)
        rewards_2[~self._is_goal, 0] = r1[~self._is_goal]
        rewards_2[self._is_goal, 1] = r1[self._is_goal] * 2.0 + 1.0
        # Attach buffer_id, partition, group, quality to planner_samples
        samples = extras.get("planner_samples")
        if samples is not None:
            n = samples["planner_obs"].shape[0]
            half = n // 2
            buf_id = torch.zeros(n, dtype=torch.long)
            buf_id[half:] = 1
            samples["buffer_id"] = buf_id
            samples["partition"] = torch.arange(n, dtype=torch.long) % 4
            samples["group"] = samples["partition"] // 2
            samples["quality"] = torch.linspace(-2.0, -0.1, n)
        return obs, rewards_2, dones, extras


def _stage3_runner(env, tmp_path=None, **alg_overrides):
    alg_cfg = {
        "class_name": "ContactPlannerPPO",
        "num_learning_epochs": 1,
        "num_mini_batches": 2,
        "learning_rate": 1e-3,
        "schedule": "adaptive",
        "desired_kl": 0.01,
        "value_mask_group": "env_type",
        "critic_learning_rates": [None, 1e-3],
        "critic_warmup_iterations": [0, 3],
        "critic_value_clipping": [True, True],
        "planner_class_name": "MlpContactPlanner",
        "planner_kwargs": {**PLANNER_INPUTS, **SMALL_MLP, "num_bodies": env.NUM_BODIES},
        "planner_target_components": ("contact_targets",),
        "planner_gate_group": "contact_source",
        "planner_critic_targets": [("critic_goal", ("planned_contacts",))],
        "planner_replay_num_partitions": 4,
        "planner_replay_partition_capacity": 32,
        "planner_goal_replay_kwargs": {
            "num_partitions": 4,
            "capacity_per_partition": 32,
            "eviction": "quality",
        },
        "planner_min_samples": 16,
        "planner_batch_size": 16,
        "planner_num_updates": 2,
        "planner_optimizer_kwargs": {"lr": 1e-3},
        **alg_overrides,
    }
    cfg = {
        "policy": {
            "class_name": "ActorCritic",
            "actor_hidden_dims": [32],
            "critic_hidden_dims": [32],
            "activation": "elu",
            "init_noise_std": 1.0,
            "critic_obs_groups": ["critic", "critic_goal"],
        },
        "algorithm": alg_cfg,
        "normalizers": {"policy": {"class_name": "EmpiricalNormalization"}},
        "num_steps_per_env": 4,
        "save_interval": 1000,
        "log_interval": 1000,
    }
    return OnPolicyRunner(env, cfg, log_dir=None if tmp_path is None else str(tmp_path), device="cpu")


# -- R1: Multi-critic with distinct observation groups ------------------------------------------


def test_r1_multi_critic_distinct_obs_groups():
    env = FakeStage3Env(num_envs=8)
    obs_format = env.get_obs_format()
    ac = ActorCritic(
        obs_format,
        env.num_actions,
        actor_hidden_dims=[16],
        critic_hidden_dims=[16],
        activation="elu",
        num_rewards=2,
        critic_obs_groups=["critic", "critic_goal"],
    )
    dim_c0 = sum(int(torch.tensor(s).prod()) for s in obs_format["critic"].values())
    dim_c1 = sum(int(torch.tensor(s).prod()) for s in obs_format["critic_goal"].values())
    assert dim_c0 != dim_c1
    assert ac.critics[0][0].in_features == dim_c0
    assert ac.critics[1][0].in_features == dim_c1
    _, extras = env.get_observations()
    cat_obs = torch.cat([extras["observations"]["critic"], extras["observations"]["critic_goal"]], dim=-1)
    vals = ac.evaluate(cat_obs)
    assert vals.shape == (8, 2)


# -- R2 + R3: Value masks, fixed critic LR, warmup actor mask & value clipping ------------------


def test_r2_r3_masked_advantages_warmup_and_fixed_critic_lr():
    torch.manual_seed(0)
    env = FakeStage3Env(num_envs=16)
    obs_format = env.get_obs_format()
    ac = ActorCritic(
        obs_format,
        env.num_actions,
        actor_hidden_dims=[16],
        critic_hidden_dims=[16],
        activation="elu",
        num_rewards=2,
        critic_obs_groups=["critic", "critic_goal"],
    )
    ppo = PPO(
        ac,
        num_learning_epochs=1,
        num_mini_batches=2,
        learning_rate=1e-3,
        schedule="adaptive",
        desired_kl=0.01,
        value_mask_group="env_type",
        critic_learning_rates=[None, 5e-4],
        critic_warmup_iterations=[0, 3],
        critic_value_clipping=[True, True],
    )
    # Optimizer should have 2 param groups: adaptive (actor + critic 0) and fixed (critic 1)
    assert len(ppo.optimizer.param_groups) == 2
    assert ppo.optimizer.param_groups[0]["adaptive"] is True
    assert ppo.optimizer.param_groups[1]["adaptive"] is False
    assert ppo.optimizer.param_groups[1]["lr"] == pytest.approx(5e-4)

    ppo.init_storage(env.num_envs, 4, obs_format, env.num_actions, num_rewards=2)
    assert ppo.storage.value_masks is not None

    # Verify masked advantage normalization: only active rows contribute to mean/std, inactive rows are 0
    obs, extras = env.get_observations()
    for _ in range(4):
        actions = ppo.act(obs, extras["observations"])
        obs, rewards, dones, step_extras = env.step(actions)
        ppo.process_env_step(rewards, dones, step_extras, obs, step_extras["observations"])
        extras = step_extras
    ppo.compute_returns(extras["observations"])
    masks = ppo.storage.value_masks  # (T, N, 2)
    adv = ppo.storage.advantages  # (T, N, 2)
    assert torch.all(adv[masks < 0.5] == 0.0)
    for k in range(2):
        active = adv[..., k][masks[..., k] > 0.5]
        assert active.mean().abs() < 1e-5
        assert (active.std() - 1.0).abs() < 0.1

    # During warmup (iter 0 < 3), critic 1's lr stays fixed even if adaptive lr changes
    ppo.learning_rate = 2e-3
    losses_w, _ = ppo.update(0)
    assert "value_loss" in losses_w
    assert ppo.optimizer.param_groups[1]["lr"] == pytest.approx(5e-4)

    # Verify warmup completely masks out goal envs from surrogate loss when only goal envs are active
    # (check by setting all masks to column 1 and verifying actor MLP grad is identically zero)
    ppo.storage.value_masks.zero_()
    ppo.storage.value_masks[..., 1] = 1.0
    critic1_before = [p.clone() for p in ac.critics[1].parameters()]
    ppo.update(1)  # still < 3
    for p in ac.actor.parameters():
        assert p.grad is None or torch.all(p.grad == 0.0)
    # Critic 1 SHOULD still update during warmup!
    assert any(not torch.equal(b, a) for b, a in zip(critic1_before, ac.critics[1].parameters()))


# -- R4: PartitionedReplayBuffer quality eviction & state_dict round-trip -----------------------


def test_r4_partitioned_replay_quality_eviction_and_round_trip():
    specs = {"x": TensorSpec((2,), torch.float32)}
    buf = PartitionedReplayBuffer(num_partitions=2, capacity_per_partition=3, specs=specs, eviction="quality")

    # Fill partition 0 with 3 items of quality [-3.0, -1.0, -2.0]
    buf.add(
        {
            "x": torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
            "partition": torch.tensor([0, 0, 0]),
            "group": torch.tensor([0, 0, 0]),
            "quality": torch.tensor([-3.0, -1.0, -2.0]),
        }
    )
    assert len(buf) == 3

    # Add a better item (quality -0.5): should evict worst (-3.0 -> x=[1,0])
    buf.add(
        {
            "x": torch.tensor([[4.0, 0.0]]),
            "partition": torch.tensor([0]),
            "group": torch.tensor([0]),
            "quality": torch.tensor([-0.5]),
        }
    )
    assert len(buf) == 3
    stored_x0 = set(buf._buffers["x"][0, :, 0].tolist())
    assert stored_x0 == {2.0, 3.0, 4.0}

    # Add a worse item (quality -5.0): should be rejected (not replace anything)
    buf.add(
        {
            "x": torch.tensor([[9.0, 0.0]]),
            "partition": torch.tensor([0]),
            "group": torch.tensor([0]),
            "quality": torch.tensor([-5.0]),
        }
    )
    assert set(buf._buffers["x"][0, :, 0].tolist()) == {2.0, 3.0, 4.0}

    # State dict round-trip preserves quality
    state = buf.state_dict()
    assert "quality" in state
    buf2 = PartitionedReplayBuffer(num_partitions=2, capacity_per_partition=3, specs=specs, eviction="quality")
    buf2.load_state_dict(state)
    torch.testing.assert_close(buf2._quality, buf._quality)
    torch.testing.assert_close(buf2._buffers["x"], buf._buffers["x"])


# -- R5 + D13: Dual replay buffer routing, mixin critic_goal injection, sidecar round-trip ------


def test_r5_d13_dual_replay_and_critic_goal_target_injection(tmp_path):
    torch.manual_seed(0)
    env = FakeStage3Env(num_envs=16)
    runner = _stage3_runner(env, tmp_path)
    runner.log = lambda locs, *args, **kwargs: None

    # D13: Verify act() overwrites sentinel 99.0 in critic_goal's planned_contacts slot with p_hat
    obs, extras = env.get_observations()
    extra_obs = extras["observations"]
    obs = runner._prepare_extra_obs(extra_obs)
    runner.alg.act(obs, extra_obs)
    planned = runner.alg.get_policy_feedback()["planned_contacts"].reshape(env.num_envs, -1)
    dim_c0 = sum(int(torch.tensor(s).prod()) for s in env.get_obs_format()["critic"].values())
    slot, _ = get_obs_slice(env.get_obs_format()["critic_goal"], "planned_contacts")
    critic_goal_stored = runner.alg.transition.critic_observations[:, dim_c0:]
    torch.testing.assert_close(critic_goal_stored[:, slot], planned, atol=1e-6, rtol=0)

    # Run 4 iterations (crosses warmup=3) and check dual buffers + sidecar save/load
    runner.learn(num_learning_iterations=4)
    assert runner.alg.planner_goal_replay is not None
    assert len(runner.alg.planner_replay) > 0
    assert len(runner.alg.planner_goal_replay) > 0

    ckpt_path = str(tmp_path / "model_4.pt")
    runner.save(ckpt_path)
    reloaded = _stage3_runner(env)
    reloaded.load(ckpt_path)
    assert len(reloaded.alg.planner_replay) == len(runner.alg.planner_replay)
    assert len(reloaded.alg.planner_goal_replay) == len(runner.alg.planner_goal_replay)
    torch.testing.assert_close(reloaded.alg.planner_goal_replay._quality, runner.alg.planner_goal_replay._quality)


# -- R6: ckpt_manipulator.add_goal_critic Stage-2 -> Stage-3 transition -------------------------


def test_r6_add_goal_critic_checkpoint_transition():
    torch.manual_seed(0)
    # Build a Stage-2 single-critic ContactPlannerPPO checkpoint
    env2 = FakeContactPlannerEnv(num_envs=16)
    obs_fmt2 = env2.get_obs_format()
    ac2 = ActorCritic(obs_fmt2, env2.num_actions, [32], [32], "elu", init_noise_std=1.0)
    alg2 = ContactPlannerPPO(
        ac2,
        num_learning_epochs=1,
        num_mini_batches=2,
        planner_class_name="MlpContactPlanner",
        planner_kwargs={**PLANNER_INPUTS, **SMALL_MLP, "num_bodies": env2.NUM_BODIES},
        planner_target_components=("contact_targets",),
        planner_gate_group="contact_source",
    )
    alg2.init_storage(env2.num_envs, 4, obs_fmt2, env2.num_actions)
    stage2_ckpt = {**alg2.state_dict(), "iter": 10000, "infos": None}

    # Build Stage-3 two-critic runner
    env3 = FakeStage3Env(num_envs=16)
    runner3 = _stage3_runner(env3)
    fresh_c1 = {k: v.clone() for k, v in runner3.alg.actor_critic.critics[1].state_dict().items()}

    # Manipulate Stage-2 checkpoint for Stage-3
    manipulated = ckpt_manipulator.add_goal_critic(stage2_ckpt, runner3.alg.state_dict())
    assert manipulated["iter"] == 0
    runner3.alg.load_state_dict(manipulated)

    # Actor, critic 0, and planner weights should match Stage-2; critic 1 should remain fresh
    for k, v in ac2.actor.state_dict().items():
        assert torch.equal(runner3.alg.actor_critic.actor.state_dict()[k], v)
    for k, v in ac2.critic.state_dict().items():
        assert torch.equal(runner3.alg.actor_critic.critics[0].state_dict()[k], v)
    for k, v in alg2.planner.state_dict().items():
        assert torch.equal(runner3.alg.planner.state_dict()[k], v)
    for k, v in fresh_c1.items():
        assert torch.equal(runner3.alg.actor_critic.critics[1].state_dict()[k], v)

    # Resuming a Stage-3 checkpoint passes through unchanged and preserves iter
    stage3_resume = {**runner3.alg.state_dict(), "iter": 420, "infos": None}
    resumed = ckpt_manipulator.add_goal_critic(stage3_resume, runner3.alg.state_dict())
    assert resumed["iter"] == 420


class FakeEpisodicStage3Env(FakeStage3Env):
    """FakeStage3Env emitting per-episode ``episode_id`` and constant-per-episode ``quality``."""

    def __init__(self, num_envs=16, episode_length=8, seed=0, emit_empty_every: int | None = None):
        super().__init__(num_envs=num_envs, episode_length=episode_length, seed=seed)
        self._next_ep_id = 0
        self._step_count = 0
        self._emit_empty_every = emit_empty_every

    def step(self, actions):
        obs, rewards_2, dones, extras = super().step(actions)
        self._step_count += 1
        samples = extras["planner_samples"]
        if self._emit_empty_every is not None and self._step_count % self._emit_empty_every == 0:
            for k, v in list(samples.items()):
                samples[k] = v[:0]
            samples["episode_id"] = torch.empty(0, dtype=torch.long)
            return obs, rewards_2, dones, extras
        n = samples["planner_obs"].shape[0]
        half = n // 2
        # 2 steps per episode so every partition gets multi-step whole episodes with unique episode_id
        ep_ids = torch.empty(n, dtype=torch.long)
        qualities = torch.empty(n, dtype=torch.float32)
        partitions = torch.empty(n, dtype=torch.long)
        for i in range(0, n, 2):
            end = min(i + 2, n)
            ep_id = self._next_ep_id
            self._next_ep_id += 1
            ep_ids[i:end] = ep_id
            qualities[i:end] = -1.0 - 0.1 * (ep_id % 5)
            partitions[i:end] = (i // 2) % 4
        samples["partition"] = partitions
        samples["group"] = partitions // 2
        samples["quality"] = qualities
        samples["episode_id"] = ep_ids
        buf_id = torch.zeros(n, dtype=torch.long)
        buf_id[half:] = 1
        samples["buffer_id"] = buf_id
        return obs, rewards_2, dones, extras


def _episodic_stage3_overrides(partition_capacity=32, **extra):
    return {
        "planner_replay_num_partitions": None,
        "planner_ref_replay_kwargs": {
            "num_partitions": 4,
            "partition_capacity": partition_capacity,
            "eviction": "episodic_quality",
            "quality_aging_rate": 0.05,
            "quality_aging_penalty": 0.1,
        },
        "planner_goal_replay_kwargs": {
            "num_partitions": 4,
            "partition_capacity": partition_capacity,
            "eviction": "episodic_quality",
            "quality_aging_rate": 0.02,
            "quality_aging_penalty": 0.05,
        },
        **extra,
    }


def test_episodic_quality_dual_replays_and_age_step_per_iteration():
    torch.manual_seed(0)
    env = FakeEpisodicStage3Env(num_envs=16, emit_empty_every=2)
    # planner_ref_replay_kwargs and planner_replay_num_partitions are mutually exclusive
    with pytest.raises(ValueError, match="exclusive"):
        _stage3_runner(
            env,
            planner_replay_num_partitions=4,
            planner_ref_replay_kwargs={"num_partitions": 4, "partition_capacity": 16, "eviction": "episodic_quality"},
        )

    runner = _stage3_runner(env, **_episodic_stage3_overrides(partition_capacity=32))
    assert isinstance(runner.alg.planner_replay, EpisodicQualityReplayBuffer)
    assert isinstance(runner.alg.planner_goal_replay, EpisodicQualityReplayBuffer)

    obs, extras = env.get_observations()
    extra_obs = extras["observations"]
    obs = runner._prepare_extra_obs(extra_obs)
    # 4 steps include empty N==0 sample steps (steps 2 and 4) and non-empty steps (1 and 3)
    for _ in range(4):
        obs, extra_obs, _, _, _ = runner.rollout_step(obs, extra_obs)
    runner.alg.compute_returns(extra_obs)

    ref_buf = runner.alg.planner_replay
    goal_buf = runner.alg.planner_goal_replay
    assert len(ref_buf) > 0 and len(goal_buf) > 0
    ref_q_before = ref_buf._quality.clone()
    goal_q_before = goal_buf._quality.clone()
    ref_valid = torch.arange(ref_buf.partition_capacity).unsqueeze(0) < ref_buf._filled.unsqueeze(1)
    goal_valid = torch.arange(goal_buf.partition_capacity).unsqueeze(0) < goal_buf._filled.unsqueeze(1)

    runner.alg.update(0)

    expected_ref = torch.where(ref_valid, ref_q_before - ref_q_before.abs() * 0.05 - 0.1, ref_q_before)
    expected_goal = torch.where(goal_valid, goal_q_before - goal_q_before.abs() * 0.02 - 0.05, goal_q_before)
    torch.testing.assert_close(ref_buf._quality, expected_ref)
    torch.testing.assert_close(goal_buf._quality, expected_goal)


def test_every_checkpoint_mode_saves_and_loads_both_ref_and_goal_buffers(tmp_path):
    torch.manual_seed(0)
    env = FakeEpisodicStage3Env(num_envs=16)
    overrides = _episodic_stage3_overrides(partition_capacity=32, planner_replay_checkpoint="every")
    runner = _stage3_runner(env, tmp_path, **overrides)
    runner.log = lambda locs, *args, **kwargs: None
    runner.learn(num_learning_iterations=2)

    ckpt_path = str(tmp_path / "model_2.pt")
    assert not os.path.exists(tmp_path / runner.alg.REPLAY_FILE)
    saved = torch.load(ckpt_path, weights_only=True)
    assert "planner_replay_state_dict" in saved
    assert "planner_goal_replay_state_dict" in saved

    reloaded = _stage3_runner(env, **overrides)
    reloaded.load(ckpt_path)
    for orig, loaded in (
        (runner.alg.planner_replay, reloaded.alg.planner_replay),
        (runner.alg.planner_goal_replay, reloaded.alg.planner_goal_replay),
    ):
        assert len(loaded) == len(orig) > 0
        assert torch.equal(loaded._filled, orig._filled)
        assert torch.equal(loaded._group, orig._group)
        assert torch.equal(loaded._quality, orig._quality)
        assert torch.equal(loaded._episode, orig._episode)
        for name in orig._buffers:
            assert torch.equal(loaded._buffers[name], orig._buffers[name])


def test_load_auxiliary_gracefully_handles_stage2_to_stage3_mismatch(tmp_path, capsys):
    torch.manual_seed(0)
    # 1) Type mismatch: Stage-2 FIFO sidecar loaded into Stage-3 EpisodicQuality replays
    env2 = FakeContactPlannerEnv(num_envs=16)
    stage2_dir = tmp_path / "stage2"
    stage2_dir.mkdir()
    stage2_cfg = {
        "policy": {
            "class_name": "ActorCritic",
            "actor_hidden_dims": [32],
            "critic_hidden_dims": [32],
            "activation": "elu",
            "init_noise_std": 1.0,
        },
        "algorithm": {
            "class_name": "ContactPlannerPPO",
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
            "planner_class_name": "MlpContactPlanner",
            "planner_kwargs": {**PLANNER_INPUTS, **SMALL_MLP, "num_bodies": env2.NUM_BODIES},
            "planner_batch_size": 16,
            "planner_accumulation_steps": 2,
            "planner_min_samples": 16,
            "planner_replay_capacity": 64,
            "planner_replay_checkpoint": "latest",
        },
        "normalizers": {"policy": {"class_name": "EmpiricalNormalization"}},
        "num_steps_per_env": 4,
        "save_interval": 1000,
        "log_interval": 1000,
    }
    runner2 = OnPolicyRunner(env2, stage2_cfg, log_dir=str(stage2_dir), device="cpu")
    runner2.log = lambda locs, *args, **kwargs: None
    runner2.learn(num_learning_iterations=1)
    assert len(runner2.alg.planner_replay) > 0
    stage2_state = runner2.alg.state_dict()

    env3 = FakeEpisodicStage3Env(num_envs=16)
    runner3 = _stage3_runner(env3, **_episodic_stage3_overrides(partition_capacity=32, planner_replay_checkpoint="latest"))
    capsys.readouterr()
    runner3.alg.load_auxiliary(str(stage2_dir), stage2_state)
    out = capsys.readouterr().out
    assert "does not fit" in out and "'ref'" in out
    assert isinstance(runner3.alg.planner_replay, EpisodicQualityReplayBuffer)
    assert len(runner3.alg.planner_replay) == 0
    assert len(runner3.alg.planner_goal_replay) == 0

    # 2) Capacity mismatch on both ref and goal EpisodicQuality replays
    stage3_dir = tmp_path / "stage3_small"
    stage3_dir.mkdir()
    small = _stage3_runner(
        env3, stage3_dir, **_episodic_stage3_overrides(partition_capacity=16, planner_replay_checkpoint="latest")
    )
    small.log = lambda locs, *args, **kwargs: None
    small.learn(num_learning_iterations=1)
    small_state = small.alg.state_dict()

    large = _stage3_runner(env3, **_episodic_stage3_overrides(partition_capacity=32, planner_replay_checkpoint="latest"))
    capsys.readouterr()
    large.alg.load_auxiliary(str(stage3_dir), small_state)
    out2 = capsys.readouterr().out
    assert "'ref'" in out2 and "'goal'" in out2 and "does not fit" in out2
    assert len(large.alg.planner_replay) == 0 and large.alg.planner_replay.partition_capacity == 32
    assert len(large.alg.planner_goal_replay) == 0 and large.alg.planner_goal_replay.partition_capacity == 32


def test_episodic_quality_replay_resume_avoids_episode_id_collision_with_fresh_env(tmp_path):
    torch.manual_seed(0)
    # Run 1: populate and save checkpoint + sidecar with episode IDs starting from 0
    env1 = FakeEpisodicStage3Env(num_envs=16)
    overrides = _episodic_stage3_overrides(partition_capacity=32, planner_replay_checkpoint="latest")
    runner1 = _stage3_runner(env1, tmp_path, **overrides)
    runner1.log = lambda locs, *args, **kwargs: None
    runner1.learn(num_learning_iterations=2)
    ckpt_path = str(tmp_path / "model_2.pt")
    assert len(runner1.alg.planner_replay) > 0 and len(runner1.alg.planner_goal_replay) > 0

    # Run 2: brand new env whose episode_id counter restarts at 0!
    env2 = FakeEpisodicStage3Env(num_envs=16)
    assert env2._next_ep_id == 0
    runner2 = _stage3_runner(env2, tmp_path, **overrides)
    runner2.log = lambda locs, *args, **kwargs: None
    runner2.load(ckpt_path)
    assert runner2.alg.planner_replay._episode_id_offset > 0
    assert runner2.alg.planner_goal_replay._episode_id_offset > 0
    # Stepping and training with fresh episode IDs starting at 0 must NOT collide
    runner2.learn(num_learning_iterations=2)

    # Duplicate episode_id within the SAME resumed run must still raise ValueError
    ref_buf = runner2.alg.planner_replay
    obs_dim = ref_buf.specs["planner_obs"].shape[0]
    nb = ref_buf.specs["target_pos"].shape[0]
    sample = {
        "planner_obs": torch.zeros(2, obs_dim),
        "target_pos": torch.zeros(2, nb, 3),
        "target_valid": torch.ones(2, nb, dtype=torch.bool),
        "partition": torch.tensor([0, 0], dtype=torch.long),
        "group": torch.tensor([0, 0], dtype=torch.long),
        "quality": torch.tensor([100.0, 100.0], dtype=torch.float32),
        "episode_id": torch.tensor([9999, 9999], dtype=torch.long),
    }
    ref_buf.add(sample)
    with pytest.raises(ValueError, match="already stored"):
        ref_buf.add(sample)


def test_cpu_replay_accepts_cuda_samples_for_quality_and_episodic_quality():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    specs = {"x": TensorSpec((2,), torch.float32)}
    cuda = torch.device("cuda")

    # Legacy PartitionedReplayBuffer(eviction="quality") on CPU fed with CUDA samples
    pbuf = PartitionedReplayBuffer(num_partitions=2, capacity_per_partition=2, specs=specs, device="cpu", eviction="quality")
    pbuf.add(
        {
            "x": torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], device=cuda),
            "partition": torch.tensor([0, 0, 0], device=cuda),
            "group": torch.tensor([0, 0, 0], device=cuda),
            "quality": torch.tensor([-3.0, -1.0, -2.0], device=cuda),
        }
    )
    assert len(pbuf) == 2 and pbuf._buffers["x"].device.type == "cpu"
    assert set(pbuf._buffers["x"][0, :, 0].tolist()) == {2.0, 3.0}

    # EpisodicQualityReplayBuffer on CPU fed with CUDA samples
    ebuf = EpisodicQualityReplayBuffer(num_partitions=2, partition_capacity=4, specs=specs, device="cpu")
    ebuf.add(
        {
            "x": torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]], device=cuda),
            "partition": torch.tensor([0, 0, 1, 1], device=cuda),
            "group": torch.tensor([0, 0, 1, 1], device=cuda),
            "quality": torch.tensor([-2.0, -2.0, -1.0, -1.0], device=cuda),
            "episode_id": torch.tensor([0, 0, 1, 1], device=cuda),
        }
    )
    assert len(ebuf) == 4 and ebuf._buffers["x"].device.type == "cpu"


def test_every_checkpoint_mode_gracefully_handles_stage2_to_stage3_mismatch(tmp_path, capsys):
    torch.manual_seed(0)
    # Stage-2 checkpoint saved in "every" mode (FIFO replay embedded in state_dict)
    env2 = FakeContactPlannerEnv(num_envs=16)
    stage2_cfg = {
        "policy": {
            "class_name": "ActorCritic",
            "actor_hidden_dims": [32],
            "critic_hidden_dims": [32],
            "activation": "elu",
            "init_noise_std": 1.0,
        },
        "algorithm": {
            "class_name": "ContactPlannerPPO",
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
            "planner_class_name": "MlpContactPlanner",
            "planner_kwargs": {**PLANNER_INPUTS, **SMALL_MLP, "num_bodies": env2.NUM_BODIES},
            "planner_batch_size": 16,
            "planner_accumulation_steps": 2,
            "planner_min_samples": 16,
            "planner_replay_capacity": 64,
            "planner_replay_checkpoint": "every",
        },
        "normalizers": {"policy": {"class_name": "EmpiricalNormalization"}},
        "num_steps_per_env": 4,
        "save_interval": 1000,
        "log_interval": 1000,
    }
    runner2 = OnPolicyRunner(env2, stage2_cfg, log_dir=str(tmp_path / "s2"), device="cpu")
    runner2.log = lambda locs, *args, **kwargs: None
    runner2.learn(num_learning_iterations=1)
    stage2_ckpt = {**runner2.alg.state_dict(), "iter": 100, "infos": None}
    assert "planner_replay_state_dict" in stage2_ckpt

    # Transition Stage-2 "every" checkpoint -> Stage-3 "every" EpisodicQualityReplayBuffer
    env3 = FakeEpisodicStage3Env(num_envs=16)
    runner3 = _stage3_runner(env3, **_episodic_stage3_overrides(partition_capacity=32, planner_replay_checkpoint="every"))
    manipulated = ckpt_manipulator.add_goal_critic(stage2_ckpt, runner3.alg.state_dict())
    capsys.readouterr()
    runner3.alg.load_state_dict(manipulated)
    out = capsys.readouterr().out
    assert "does not fit" in out and "'ref'" in out
    assert isinstance(runner3.alg.planner_replay, EpisodicQualityReplayBuffer)
    assert len(runner3.alg.planner_replay) == 0 and len(runner3.alg.planner_goal_replay) == 0

    # Capacity mismatch on BOTH ref and goal in "every" mode
    small = _stage3_runner(
        env3, tmp_path / "s3_small", **_episodic_stage3_overrides(partition_capacity=16, planner_replay_checkpoint="every")
    )
    small.log = lambda locs, *args, **kwargs: None
    small.learn(num_learning_iterations=1)
    small_state = small.alg.state_dict()

    large = _stage3_runner(env3, **_episodic_stage3_overrides(partition_capacity=32, planner_replay_checkpoint="every"))
    capsys.readouterr()
    large.alg.load_state_dict(small_state)
    out2 = capsys.readouterr().out
    assert "'ref'" in out2 and "'goal'" in out2 and "does not fit" in out2
    assert len(large.alg.planner_replay) == 0 and large.alg.planner_replay.partition_capacity == 32
    assert len(large.alg.planner_goal_replay) == 0 and large.alg.planner_goal_replay.partition_capacity == 32


def test_masked_ppo_entropy_kl_mixing_weights_and_unmasked_warmup():
    torch.manual_seed(0)
    env = FakeStage3Env(num_envs=16)
    obs_format = env.get_obs_format()
    ac = ActorCritic(
        obs_format,
        env.num_actions,
        actor_hidden_dims=[16],
        critic_hidden_dims=[16],
        activation="elu",
        num_rewards=2,
        critic_obs_groups=["critic", "critic_goal"],
    )
    ppo = PPO(
        ac,
        num_learning_epochs=1,
        num_mini_batches=1,
        learning_rate=1e-3,
        entropy_coef=0.1,
        schedule="adaptive",
        desired_kl=0.01,
        value_mask_group="env_type",
        critic_learning_rates=[None, 5e-4],
        critic_warmup_iterations=[0, 3],
        critic_value_clipping=[True, True],
        advantage_mixing_weights=[1.0, 2.5],
    )
    ppo.init_storage(env.num_envs, 4, obs_format, env.num_actions, num_rewards=2)
    obs, extras = env.get_observations()
    for _ in range(4):
        actions = ppo.act(obs, extras["observations"])
        obs, rewards, dones, step_extras = env.step(actions)
        ppo.process_env_step(rewards, dones, step_extras, obs, step_extras["observations"])
        extras = step_extras
    ppo.compute_returns(extras["observations"])

    # 1) All envs inactive/warming-up (only col 1 masked on, iter 0 < warmup 3):
    #    entropy loss == 0, std & actor weights unchanged, adaptive LR unchanged even if inactive KL is huge.
    ppo.storage.value_masks.zero_()
    ppo.storage.value_masks[..., 1] = 1.0
    ppo.storage.mu.add_(50.0)  # would produce huge KL if ungated
    std_before = ac.std.detach().clone()
    actor_before = [p.detach().clone() for p in ac.actor.parameters()]
    lr_before = ppo.learning_rate
    losses, _ = ppo.update(0)
    assert float(losses["entropy"]) == 0.0
    assert float(losses["surrogate_loss"]) == 0.0
    assert torch.equal(ac.std.detach(), std_before)
    for b, a in zip(actor_before, ac.actor.parameters()):
        assert torch.equal(b, a.detach())
    assert ppo.learning_rate == pytest.approx(lr_before)

    # 2) Half active (col 0), half warming-up (col 1): huge KL on inactive envs must NOT distort adaptive LR
    obs, extras = env.get_observations()
    for _ in range(4):
        actions = ppo.act(obs, extras["observations"])
        obs, rewards, dones, step_extras = env.step(actions)
        ppo.process_env_step(rewards, dones, step_extras, obs, step_extras["observations"])
        extras = step_extras
    ppo.compute_returns(extras["observations"])
    # Make col 1 envs (second half) have massive KL while col 0 envs (first half) have KL ~= desired_kl (0.01)
    with torch.no_grad():
        ppo.storage.mu[:, env.num_envs // 2 :].add_(100.0)
        # For active envs: delta_mu so per-sample KL = 0.5 * sum(delta^2 / sigma^2) ~= 0.01 (inside [0.005, 0.02])
        delta = (2.0 * 0.01 / env.num_actions) ** 0.5 * ppo.storage.sigma[:, : env.num_envs // 2]
        ppo.storage.mu[:, : env.num_envs // 2].add_(delta)
    ppo.learning_rate = 1e-3
    ppo.update(1)  # col 1 still warming up; active KL ~= 0.01 stays in deadband -> LR must not drop
    assert ppo.learning_rate == pytest.approx(1e-3)

    # 3) advantage_mixing_weights respected in masked branch (after warmup, iter 5 >= 3)
    ppo.current_learning_iteration = 5
    mb = next(ppo.storage.mini_batch_generator(1, 1))
    # Force non-unit ratio and only col 1 active so surrogate_loss scales linearly with weight[1]
    mb_col1 = mb._replace(
        value_masks=torch.tensor([0.0, 1.0]).expand_as(mb.value_masks),
        advantages=torch.ones_like(mb.advantages),
        old_actions_log_prob=mb.old_actions_log_prob - 0.1,
    )
    ppo.advantage_mixing_weights = torch.tensor([1.0, 1.0])
    l1, _, _ = ppo.compute_losses(mb_col1)
    ppo.advantage_mixing_weights = torch.tensor([1.0, 2.5])
    l2, _, _ = ppo.compute_losses(mb_col1)
    assert float(l2["surrogate_loss"]) == pytest.approx(2.5 * float(l1["surrogate_loss"]), rel=1e-5)

    # 4) critic_warmup_iterations applied even when value_masks is None
    ac_nomask = ActorCritic(
        obs_format,
        env.num_actions,
        actor_hidden_dims=[16],
        critic_hidden_dims=[16],
        activation="elu",
        num_rewards=2,
        critic_obs_groups=["critic", "critic_goal"],
    )
    ppo_nomask = PPO(
        ac_nomask,
        num_learning_epochs=1,
        num_mini_batches=1,
        learning_rate=1e-3,
        entropy_coef=0.1,
        schedule="adaptive",
        desired_kl=0.01,
        value_mask_group=None,
        critic_warmup_iterations=[0, 3],
    )
    ppo_nomask.init_storage(env.num_envs, 2, obs_format, env.num_actions, num_rewards=2)
    obs, extras = env.get_observations()
    for _ in range(2):
        actions = ppo_nomask.act(obs, extras["observations"])
        obs, rewards, dones, step_extras = env.step(actions)
        ppo_nomask.process_env_step(rewards, dones, step_extras, obs, step_extras["observations"])
        extras = step_extras
    ppo_nomask.compute_returns(extras["observations"])
    mb_nm = next(ppo_nomask.storage.mini_batch_generator(1, 1))
    assert mb_nm.value_masks is None
    only_c1_adv = torch.zeros_like(mb_nm.advantages)
    only_c1_adv[..., 1] = 1.0
    mb_nm = mb_nm._replace(advantages=only_c1_adv)
    ppo_nomask.current_learning_iteration = 0
    loss_warm, _, _ = ppo_nomask.compute_losses(mb_nm)
    assert float(loss_warm["surrogate_loss"]) == 0.0
    ppo_nomask.current_learning_iteration = 3
    loss_post, _, _ = ppo_nomask.compute_losses(mb_nm)
    assert abs(float(loss_post["surrogate_loss"])) > 0.1

    # All critics warming up without value_masks: entropy & LR gated, critic still updates
    ppo_all_warm = PPO(
        ac_nomask,
        num_learning_epochs=1,
        num_mini_batches=1,
        learning_rate=1e-3,
        entropy_coef=0.1,
        schedule="adaptive",
        desired_kl=0.01,
        value_mask_group=None,
        critic_warmup_iterations=[3, 3],
    )
    ppo_all_warm.storage = ppo_nomask.storage
    ppo_all_warm.storage.mu.add_(50.0)
    std_b = ac_nomask.std.detach().clone()
    critic_b = [p.detach().clone() for p in ac_nomask.critics.parameters()]
    losses_aw, _ = ppo_all_warm.update(0)
    assert float(losses_aw["entropy"]) == 0.0
    assert float(losses_aw["surrogate_loss"]) == 0.0
    assert torch.equal(ac_nomask.std.detach(), std_b)
    assert ppo_all_warm.learning_rate == pytest.approx(1e-3)
    assert any(not torch.equal(b, a.detach()) for b, a in zip(critic_b, ac_nomask.critics.parameters()))


def test_sample_planner_batch_shuffles_ref_and_goal():
    torch.manual_seed(0)
    env = FakeStage3Env(num_envs=16)
    runner = _stage3_runner(env, planner_batch_size=64, planner_accumulation_steps=4)
    alg = runner.alg
    obs_dim = alg.planner_replay.specs["planner_obs"].shape[0]
    nb = alg.planner_replay.specs["target_pos"].shape[0]

    # Ref buffer has obs=0, target_pos=0, target_valid=False; goal buffer has obs=1, target_pos=1, target_valid=True
    n = 32
    alg.planner_replay.add(
        {
            "planner_obs": torch.zeros(n, obs_dim),
            "target_pos": torch.zeros(n, nb, 3),
            "target_valid": torch.zeros(n, nb, dtype=torch.bool),
            "partition": torch.arange(n) % 4,
            "group": (torch.arange(n) % 4) // 2,
        }
    )
    alg.planner_goal_replay.add(
        {
            "planner_obs": torch.ones(n, obs_dim),
            "target_pos": torch.ones(n, nb, 3),
            "target_valid": torch.ones(n, nb, dtype=torch.bool),
            "partition": torch.arange(n) % 4,
            "group": (torch.arange(n) % 4) // 2,
            "quality": torch.full((n,), -1.0),
        }
    )
    batch = alg._sample_planner_batch(64)
    is_goal = batch["planner_obs"][:, 0] > 0.5
    assert int(is_goal.sum()) == 32
    # Must be shuffled rather than [ref*32, goal*32]
    assert not torch.equal(is_goal, torch.cat([torch.zeros(32, dtype=torch.bool), torch.ones(32, dtype=torch.bool)]))
    # Row alignment preserved across all keys
    assert torch.equal(batch["target_pos"][:, 0, 0] > 0.5, is_goal)
    assert torch.equal(batch["target_valid"][:, 0], is_goal)


def test_r4_partitioned_replay_quality_nan_sanitization_and_missing_quality_load():
    specs = {"x": TensorSpec((2,), torch.float32)}
    buf = PartitionedReplayBuffer(num_partitions=2, capacity_per_partition=3, specs=specs, eviction="quality")
    buf.add(
        {
            "x": torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
            "partition": torch.tensor([0, 0, 0]),
            "group": torch.tensor([0, 0, 0]),
            "quality": torch.tensor([-3.0, -1.0, -2.0]),
        }
    )
    # NaN / +Inf / -Inf qualities must NOT evict finite-quality samples
    buf.add(
        {
            "x": torch.tensor([[91.0, 0.0], [92.0, 0.0], [93.0, 0.0]]),
            "partition": torch.tensor([0, 0, 0]),
            "group": torch.tensor([0, 0, 0]),
            "quality": torch.tensor([float("nan"), float("inf"), float("-inf")]),
        }
    )
    assert set(buf._buffers["x"][0, :, 0].tolist()) == {1.0, 2.0, 3.0}
    assert torch.isfinite(buf._quality[0]).all()

    # In an empty partition, a NaN sample gets -inf quality (never NaN) and is evicted by finite samples
    buf.add(
        {
            "x": torch.tensor([[99.0, 0.0]]),
            "partition": torch.tensor([1]),
            "group": torch.tensor([1]),
            "quality": torch.tensor([float("nan")]),
        }
    )
    assert not torch.isnan(buf._quality[1]).any()
    buf.add(
        {
            "x": torch.tensor([[10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]),
            "partition": torch.tensor([1, 1, 1]),
            "group": torch.tensor([1, 1, 1]),
            "quality": torch.tensor([-100.0, -200.0, -300.0]),
        }
    )
    assert set(buf._buffers["x"][1, :, 0].tolist()) == {10.0, 20.0, 30.0}

    # Loading a FIFO state_dict (missing "quality") into a quality buffer must not crash and must reset _quality to -inf
    fifo = PartitionedReplayBuffer(num_partitions=2, capacity_per_partition=3, specs=specs, eviction="fifo")
    fifo.add(
        {
            "x": torch.tensor([[7.0, 0.0]]),
            "partition": torch.tensor([0]),
            "group": torch.tensor([0]),
        }
    )
    fifo_state = fifo.state_dict()
    assert "quality" not in fifo_state
    buf.load_state_dict(fifo_state)
    assert torch.all(buf._quality == -float("inf"))
    assert len(buf) == 1

    # Loading a state_dict with NaN quality sanitizes it to -inf
    bad_state = buf.state_dict()
    bad_state["quality"] = bad_state["quality"].clone()
    bad_state["quality"][0, 0] = float("nan")
    buf.load_state_dict(bad_state)
    assert not torch.isnan(buf._quality).any()


def test_r6_add_goal_critic_resets_planner_replay_samples_total_and_skips_stage2_sidecar(tmp_path):
    torch.manual_seed(0)
    env2 = FakeContactPlannerEnv(num_envs=16)
    stage2_cfg = {
        "policy": {
            "class_name": "ActorCritic",
            "actor_hidden_dims": [32],
            "critic_hidden_dims": [32],
            "activation": "elu",
            "init_noise_std": 1.0,
        },
        "algorithm": {
            "class_name": "ContactPlannerPPO",
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
            "planner_class_name": "MlpContactPlanner",
            "planner_kwargs": {**PLANNER_INPUTS, **SMALL_MLP, "num_bodies": env2.NUM_BODIES},
            "planner_batch_size": 16,
            "planner_accumulation_steps": 2,
            "planner_min_samples": 16,
            "planner_replay_capacity": 64,
            "planner_replay_checkpoint": "latest",
        },
        "normalizers": {"policy": {"class_name": "EmpiricalNormalization"}},
        "num_steps_per_env": 4,
        "save_interval": 1000,
        "log_interval": 1000,
    }
    runner2 = OnPolicyRunner(env2, stage2_cfg, log_dir=str(tmp_path), device="cpu")
    runner2.log = lambda locs, *args, **kwargs: None
    runner2.learn(num_learning_iterations=1)
    ckpt_path = str(tmp_path / "model_1.pt")
    assert runner2.alg._planner_samples_total > 0
    assert os.path.exists(tmp_path / runner2.alg.REPLAY_FILE)

    # Load Stage-2 checkpoint via add_goal_critic into Stage-3 runner
    env3 = FakeStage3Env(num_envs=16)
    runner3 = _stage3_runner(env3, tmp_path / "stage3", planner_replay_checkpoint="latest")
    runner3.cfg["ckpt_manipulator"] = "add_goal_critic"
    manipulated = ckpt_manipulator.add_goal_critic(
        torch.load(ckpt_path, weights_only=True), runner3.alg.state_dict()
    )
    assert manipulated["planner_replay_samples_total"] == 0
    assert manipulated["iter"] == 0

    runner3.load(ckpt_path)
    assert runner3.alg._planner_samples_total == 0
    assert len(runner3.alg.planner_replay) == 0
    assert len(runner3.alg.planner_goal_replay) == 0

    # Resuming Stage-3 checkpoint keeps planner_replay_samples_total unchanged
    runner3.alg._planner_samples_total = 777
    stage3_state = {**runner3.alg.state_dict(), "iter": 50, "infos": None}
    resumed = ckpt_manipulator.add_goal_critic(stage3_state, runner3.alg.state_dict())
    assert resumed["planner_replay_samples_total"] == 777
    assert resumed["iter"] == 50
