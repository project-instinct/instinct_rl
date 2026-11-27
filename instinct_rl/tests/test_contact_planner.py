"""Unit tests for the ACP stage-2 pieces: attention blocks, contact planners, FIFO replay and ContactPlannerPPO.

Run with ``python -m pytest instinct_rl/tests/test_contact_planner.py``; CPU only, about a minute.
"""

import os
from collections import OrderedDict

import numpy as np
import pytest
import torch

from instinct_rl.algorithms import PPO, ContactPlannerPPO
from instinct_rl.modules import (
    ActorCritic,
    AttentionContactPlanner,
    CrossAttention,
    EmpiricalNormalization,
    FiLM,
    MlpContactPlanner,
)
from instinct_rl.runners import OnPolicyRunner
from instinct_rl.storage.replay_storage import (
    EpisodicQualityReplayBuffer,
    FifoReplayBuffer,
    PartitionedReplayBuffer,
    TensorSpec,
)
from instinct_rl.tests.fake_env import FakeContactPlannerEnv
from instinct_rl.utils import ckpt_manipulator
from instinct_rl.utils.utils import get_obs_slice

SMALL_ATTENTION = dict(
    d_model=16,
    num_heads=4,
    point_embedding_size=8,
    cnn_channels=(4, 8),
    cnn_kernel_size=3,
    terrain_context_sizes=(16, 16),
    encoder_hidden_sizes=(32,),
    film_hidden_sizes=(16,),
    occupancy_hidden_sizes=(32,),
)
SMALL_MLP = dict(hidden_sizes=(64, 64))
PLANNER_INPUTS = dict(points_xy_component="points_xy", points_z_component="points_z", context_components=["proprio"])


def _num_params(module):
    return sum(p.numel() for p in module.parameters())


def _planner(cls, env=None, **kwargs):
    env = env or FakeContactPlannerEnv()
    size = SMALL_ATTENTION if cls is AttentionContactPlanner else SMALL_MLP
    return cls(
        input_segments=env.get_obs_format()["planner"],
        num_bodies=env.NUM_BODIES,
        **PLANNER_INPUTS,
        **{**size, **kwargs},
    )


# -- attention blocks ----------------------------------------------------------------------------


def test_film_broadcasts_and_starts_near_identity():
    film = FiLM(cond_size=6, feature_size=5, hidden_sizes=(8,))
    x, cond = torch.randn(3, 1, 5), torch.randn(4, 6)
    assert film(x, cond).shape == (3, 4, 5)
    for p in film.generator.parameters():
        torch.nn.init.zeros_(p)
    torch.testing.assert_close(film(x, cond), x.expand(3, 4, 5))


def test_cross_attention_shapes_weights_and_parameter_layout():
    attention = CrossAttention(query_size=12, kv_size=12, d_model=12, num_heads=4)
    out, log_weights = attention(torch.randn(2, 3, 12), torch.randn(2, 7, 12))
    assert out.shape == (2, 3, 12) and log_weights.shape == (2, 4, 3, 7)
    torch.testing.assert_close(log_weights.logsumexp(-1), torch.zeros(2, 4, 3), atol=1e-6, rtol=0)
    assert _num_params(attention) == _num_params(torch.nn.MultiheadAttention(12, 4))
    with pytest.raises(ValueError):
        CrossAttention(12, 12, 10, 4)


# -- planners ------------------------------------------------------------------------------------


def _paper_segments():
    # the paper's 23-DoF planner input: 5 x 75 proprioception + 3 goal, 17 x 11 points
    return OrderedDict({"xy": (11, 17, 2), "z": (11, 17), "proprio": (375,), "goal": (3,)})


def test_planners_reproduce_the_paper_parameter_counts():
    kwargs = dict(points_xy_component="xy", points_z_component="z", context_components=["proprio", "goal"])
    assert _num_params(AttentionContactPlanner(_paper_segments(), **kwargs)) == 786_993
    assert _num_params(MlpContactPlanner(_paper_segments(), **kwargs)) == 833_322


@pytest.mark.parametrize("cls", [AttentionContactPlanner, MlpContactPlanner])
def test_planner_shapes_and_occupancy_gating(cls):
    env = FakeContactPlannerEnv(num_envs=5)
    planner = _planner(cls, env)
    obs = env.get_observations()[1]["observations"]["planner"]
    points, log_affordance, occupancy_logits = planner(obs)
    num_points = env.GRID[0] * env.GRID[1]
    assert points.shape == (5, num_points, 3)
    assert log_affordance.shape == (5, env.NUM_BODIES, num_points) and occupancy_logits.shape == (5, env.NUM_BODIES)
    torch.testing.assert_close(log_affordance.logsumexp(-1), torch.zeros(5, env.NUM_BODIES), atol=1e-5, rtol=0)
    positions, occupied = planner.predict(obs)
    assert positions.shape == (5, env.NUM_BODIES, 3) and planner.output_size == env.NUM_BODIES * 3
    assert torch.all(positions[~occupied] == 0)
    # every kept target is one of the observed points (k = 1)
    kept = positions[occupied]
    owners = occupied.nonzero()[:, 0]
    assert torch.all((points[owners] - kept.unsqueeze(1)).norm(dim=-1).min(dim=-1).values < 1e-6)


def test_top_k_decoding_and_threshold():
    planner = _planner(MlpContactPlanner, top_k=2, temperature=0.5, occupancy_threshold=0.5)
    points = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])  # (1, 3, 3)
    planner.num_points = 3
    log_affordance = torch.log(torch.tensor([[[0.1, 0.6, 0.3], [0.5, 0.2, 0.3]]]))
    positions, occupied = planner.decode(points, log_affordance, torch.tensor([[2.0, -2.0]]), top_k=2)
    w = torch.softmax(torch.log(torch.tensor([0.6, 0.3])) / 0.5, dim=0)
    torch.testing.assert_close(positions[0, 0], w[0] * points[0, 1] + w[1] * points[0, 2])
    assert occupied.tolist() == [[True, False]] and torch.all(positions[0, 1] == 0)
    top1, _ = planner.decode(points, log_affordance, torch.tensor([[2.0, 2.0]]), top_k=1)
    torch.testing.assert_close(top1[0], points[0, [1, 0]])


def test_affordance_loss_ignores_invalid_targets():
    env = FakeContactPlannerEnv(num_envs=8)
    planner = _planner(AttentionContactPlanner, env).eval()
    obs = env.get_observations()[1]["observations"]["planner"]
    target_pos, valid = env.labels(env.points_z, env.proprio)
    valid[:, 1] = False
    shifted = target_pos.clone()
    shifted[:, 1] += 3.0
    first, _ = planner.compute_loss(obs, target_pos, valid)
    second, _ = planner.compute_loss(obs, shifted, valid)
    torch.testing.assert_close(first["affordance_loss"], second["affordance_loss"])
    none_valid, _ = planner.compute_loss(obs, target_pos, torch.zeros_like(valid))
    assert float(none_valid["affordance_loss"]) == 0.0


@pytest.mark.parametrize("cls", [AttentionContactPlanner, MlpContactPlanner])
def test_planner_learns_a_synthetic_target(cls):
    torch.manual_seed(0)
    env = FakeContactPlannerEnv(num_envs=256, seed=1)
    planner = _planner(cls, env)
    optimizer = torch.optim.Adam(planner.parameters(), lr=3e-3)
    history = []
    for _ in range(300):
        env._sample_obs()
        obs = env.get_observations()[1]["observations"]["planner"]
        losses, stats = planner.compute_loss(obs, *env.labels(env.points_z, env.proprio))
        optimizer.zero_grad()
        losses["loss"].backward()
        optimizer.step()
        history.append((float(losses["loss"]), float(stats["top1_error"]), float(stats["occupancy_accuracy"])))
    first, last = np.mean(history[:10], axis=0), np.mean(history[-10:], axis=0)
    assert last[0] < 0.6 * first[0], (first, last)
    assert last[1] < 0.75 * first[1], (first, last)
    assert last[2] > 0.9, last


@pytest.mark.parametrize("cls", [AttentionContactPlanner, MlpContactPlanner])
def test_planner_onnx_matches_pytorch(cls, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    env = FakeContactPlannerEnv(num_envs=1)
    planner = _planner(cls, env)
    # non-trivial context statistics, so the exported normalizer matters
    planner.context_normalizer.update(torch.randn(64, 4) * 3.0 + 1.0)
    obs = env.get_observations()[1]["observations"]["planner"]
    path = planner.export_as_onnx(obs, str(tmp_path))
    session = ort.InferenceSession(path)
    for _ in range(5):
        env._sample_obs()
        obs = env.get_observations()[1]["observations"]["planner"]
        positions, occupancy = session.run(None, {"input": obs.numpy()})
        with torch.no_grad():
            points, log_affordance, logits = planner(obs)
            expected, _ = planner.decode(points, log_affordance, logits, planner.top_k)
        np.testing.assert_allclose(positions, expected.numpy(), atol=1e-5)
        np.testing.assert_allclose(occupancy, torch.sigmoid(logits).numpy(), atol=1e-5)


@pytest.mark.parametrize("cls", [AttentionContactPlanner, MlpContactPlanner])
def test_planner_with_an_image_input(cls):
    segments = OrderedDict({"xy": (3, 4, 2), "z": (3, 4), "proprio": (6,), "image": (1, 5, 6)})
    size = SMALL_ATTENTION if cls is AttentionContactPlanner else SMALL_MLP
    image_kwargs = dict(num_heads=4, local_dim=8, global_dim=8, prop_dim=8, hidden_size=16)
    planner = cls(
        segments,
        "xy",
        "z",
        ["proprio"],
        num_bodies=2,
        image_component="image",
        image_encoder_kwargs=image_kwargs,
        **size,
    )
    assert planner.context_size == 6 and planner.context_input_size == 6 + 8 + 8 + 8
    obs = torch.randn(5, 12 * 3 + 6 + 30)
    points, log_affordance, occupancy_logits = planner(obs)
    assert points.shape == (5, 12, 3) and log_affordance.shape == (5, 2, 12) and occupancy_logits.shape == (5, 2)
    # the image reaches the outputs
    changed = obs.clone()
    changed[:, -30:] += 1.0
    assert not torch.allclose(planner(changed)[1], log_affordance)
    losses, _ = planner.compute_loss(obs, torch.randn(5, 2, 3), torch.ones(5, 2, dtype=torch.bool))
    losses["loss"].backward()
    assert planner.image_encoder.cnn[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        cls(segments, "xy", "z", ["proprio", "image"], num_bodies=2, image_component="image", **size)


def test_planner_rejects_bad_layouts():
    segments = OrderedDict({"xy": (3, 4, 2), "z": (4, 3), "proprio": (4,)})
    with pytest.raises(ValueError):
        MlpContactPlanner(segments, "xy", "z", ["proprio"])
    with pytest.raises(ValueError):
        MlpContactPlanner(OrderedDict({"xy": (3, 4, 2), "z": (3, 4)}), "xy", "z", ["proprio"])
    with pytest.raises(TypeError):
        MlpContactPlanner(OrderedDict({"xy": (3, 4, 2), "z": (3, 4), "p": (1,)}), "xy", "z", ["p"], hidden=3)


# -- replay --------------------------------------------------------------------------------------


def _specs():
    return {"x": TensorSpec((2,)), "flag": TensorSpec((3,), torch.bool)}


def test_fifo_replay_overwrites_oldest_and_round_trips(tmp_path):
    replay = FifoReplayBuffer(5, _specs())
    assert replay.add({"x": torch.zeros(0, 2), "flag": torch.zeros(0, 3, dtype=torch.bool)}) == 0
    for start in (0, 3, 6):
        values = torch.arange(start, start + 3, dtype=torch.float)
        replay.add({"x": values[:, None].expand(-1, 2), "flag": (values[:, None] > 4).expand(-1, 3)})
    assert len(replay) == 5
    stored = sorted(replay._buffers["x"][:, 0].tolist())
    assert stored == [4.0, 5.0, 6.0, 7.0, 8.0]
    batch = replay.sample(64, generator=torch.Generator().manual_seed(0))
    assert batch["x"].shape == (64, 2) and batch["flag"].dtype == torch.bool
    assert set(batch["x"][:, 0].tolist()) <= set(stored)
    torch.save(replay.state_dict(), tmp_path / "replay.pt")
    restored = FifoReplayBuffer(5, _specs())
    restored.load_state_dict(torch.load(tmp_path / "replay.pt", weights_only=True))
    for name in ("x", "flag"):
        assert torch.equal(restored._buffers[name], replay._buffers[name])
    assert len(restored) == 5 and restored._cursor == replay._cursor
    # more samples than the capacity: the newest are kept
    replay.add({"x": torch.arange(7.0)[:, None].expand(-1, 2), "flag": torch.zeros(7, 3, dtype=torch.bool)})
    assert sorted(replay._buffers["x"][:, 0].tolist()) == [2.0, 3.0, 4.0, 5.0, 6.0]
    with pytest.raises(ValueError):
        FifoReplayBuffer(6, _specs()).load_state_dict(replay.state_dict())
    with pytest.raises(KeyError):
        replay.add({"x": torch.zeros(1, 2)})


def _partitioned_samples(values, partition, group):
    values = torch.as_tensor(values, dtype=torch.float)
    return {
        "x": values[:, None].expand(-1, 2),
        "flag": torch.zeros(len(values), 3, dtype=torch.bool),
        "partition": torch.as_tensor(partition),
        "group": torch.as_tensor(group),
    }


def test_partitioned_replay_keeps_the_newest_per_partition_and_round_trips(tmp_path):
    replay = PartitionedReplayBuffer(3, 4, _specs())
    # partition 0 gets 6 samples in two adds (only the newest 4 stay), partition 2 gets 2
    replay.add(_partitioned_samples([0, 1, 100, 2], [0, 0, 2, 0], [0, 0, 1, 0]))
    replay.add(_partitioned_samples([3, 101, 4, 5], [0, 2, 0, 0], [0, 1, 0, 0]))
    assert len(replay) == 6 and replay._filled.tolist() == [4, 0, 2]
    assert sorted(replay._buffers["x"][0, :, 0].tolist()) == [2.0, 3.0, 4.0, 5.0]
    assert sorted(replay._buffers["x"][2, :2, 0].tolist()) == [100.0, 101.0]
    # one add with more samples than a partition holds keeps its last ones
    replay.add(_partitioned_samples(list(range(10, 17)), [0] * 7, [0] * 7))
    assert sorted(replay._buffers["x"][0, :, 0].tolist()) == [13.0, 14.0, 15.0, 16.0]
    torch.save(replay.state_dict(), tmp_path / "replay.pt")
    restored = PartitionedReplayBuffer(3, 4, _specs())
    restored.load_state_dict(torch.load(tmp_path / "replay.pt", weights_only=True))
    assert torch.equal(restored._buffers["x"], replay._buffers["x"]) and torch.equal(restored._group, replay._group)
    with pytest.raises(ValueError):
        PartitionedReplayBuffer(3, 5, _specs()).load_state_dict(replay.state_dict())
    with pytest.raises(KeyError):
        replay.add({"x": torch.zeros(1, 2), "flag": torch.zeros(1, 3, dtype=torch.bool)})


def test_partitioned_replay_samples_groups_then_partitions_evenly():
    replay = PartitionedReplayBuffer(4, 1000, _specs())
    # group 0: partition 0 with 1000 samples (value 0) and partition 1 with 10 (value 1); group 1: partition 3 with 5
    replay.add(_partitioned_samples([0.0] * 1000 + [1.0] * 10 + [3.0] * 5, [0] * 1000 + [1] * 10 + [3] * 5, [0] * 1010 + [1] * 5))
    batch = replay.sample(40000, generator=torch.Generator().manual_seed(0))
    share = torch.stack([(batch["x"][:, 0] == v).float().mean() for v in (0.0, 1.0, 3.0)])
    assert torch.allclose(share, torch.tensor([0.25, 0.25, 0.5]), atol=0.02)


def _episodic_samples(values, partition, group, quality, episode_id):
    values = torch.as_tensor(values, dtype=torch.float)
    n = len(values)
    return {
        "x": values[:, None].expand(-1, 2).clone(),
        "flag": (values[:, None] > 0).expand(-1, 3).clone(),
        "partition": torch.as_tensor(partition, dtype=torch.long),
        "group": torch.as_tensor(group, dtype=torch.long),
        "quality": torch.as_tensor(quality, dtype=torch.float32),
        "episode_id": torch.as_tensor(episode_id, dtype=torch.long),
    }


def test_episodic_quality_replay_whole_episode_eviction_and_edge_cases():
    replay = EpisodicQualityReplayBuffer(3, 6, _specs())
    # N == 0 fast return without mutating state
    assert replay.add(_episodic_samples([], [], [], [], [])) == 0
    assert len(replay) == 0
    # missing required keys fail loudly (both N == 0 and N > 0)
    with pytest.raises(KeyError):
        empty = _episodic_samples([], [], [], [], [])
        empty.pop("episode_id")
        replay.add(empty)
    with pytest.raises(KeyError):
        missing_q = _episodic_samples([1.0], [0], [0], [-1.0], [1])
        missing_q.pop("quality")
        replay.add(missing_q)

    # fill partition 0 with two whole episodes of length 3: ep 1 (q=-2.0) and ep 2 (q=-1.0)
    replay.add(_episodic_samples([10, 11, 12, 20, 21, 22], [0] * 6, [0] * 6, [-2.0] * 3 + [-1.0] * 3, [1] * 3 + [2] * 3))
    assert len(replay) == 6 and replay._filled.tolist() == [6, 0, 0]
    assert set(replay._episode[0, :6].tolist()) == {1, 2}

    # tied quality with ep 1 (-2.0): never splits episodes; stored ep 1 stays whole, incoming ep 3 is dropped whole
    replay.add(_episodic_samples([30, 31, 32], [0] * 3, [0] * 3, [-2.0] * 3, [3] * 3))
    assert replay._filled[0].item() == 6
    assert sorted(replay._episode[0, :6].tolist()) == [1, 1, 1, 2, 2, 2]

    # higher-quality ep 4 (-0.5, len 3) evicts lowest-quality whole ep 1 (-2.0)
    replay.add(_episodic_samples([40, 41, 42], [0] * 3, [0] * 3, [-0.5] * 3, [4] * 3))
    assert replay._filled[0].item() == 6
    assert sorted(replay._episode[0, :6].tolist()) == [2, 2, 2, 4, 4, 4]

    # higher-quality ep 5 (0.0, len 4) evicts BOTH ep 4 and ep 2 because 4 + 3 > 6 (no splitting!);
    # vacated slots 4..5 are cleaned to quality=0.0, episode=-1
    replay.add(_episodic_samples([50, 51, 52, 53], [0] * 4, [0] * 4, [0.0] * 4, [5] * 4))
    assert replay._filled[0].item() == 4
    assert replay._episode[0, :4].tolist() == [5, 5, 5, 5]
    assert replay._episode[0, 4:].tolist() == [-1, -1]
    assert replay._quality[0, 4:].tolist() == [0.0, 0.0]
    assert replay._buffers["x"][0, :4, 0].tolist() == [50.0, 51.0, 52.0, 53.0]

    # single episode exceeding partition_capacity keeps its first partition_capacity steps in arrival order
    replay.add(_episodic_samples(list(range(100, 109)), [0] * 9, [0] * 9, [10.0] * 9, [6] * 9))
    assert replay._filled[0].item() == 6
    assert replay._episode[0, :6].tolist() == [6] * 6
    assert replay._buffers["x"][0, :6, 0].tolist() == [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]

    # lower-quality overlong episode does not displace ep 6
    replay.add(_episodic_samples(list(range(200, 209)), [0] * 9, [0] * 9, [5.0] * 9, [7] * 9))
    assert replay._episode[0, :6].tolist() == [6] * 6

    # duplicate episode_id in same partition fails loudly; inconsistent quality within an episode fails loudly
    with pytest.raises(ValueError, match="already stored"):
        replay.add(_episodic_samples([1.0], [0], [0], [20.0], [6]))
    with pytest.raises(ValueError, match="same for all steps"):
        replay.add(_episodic_samples([1.0, 2.0], [1, 1], [0, 0], [-1.0, -2.0], [10, 10]))


def test_episodic_quality_replay_sign_safe_aging_evicts_old_negative_quality_episodes():
    replay = EpisodicQualityReplayBuffer(2, 6, _specs(), quality_aging_rate=0.1, quality_aging_penalty=0.2)
    # negative quality scores (e.g. negated mechanical work)
    replay.add(_episodic_samples([1, 2, 3, 4, 5, 6], [0] * 6, [0] * 6, [-1.0] * 3 + [-2.0] * 3, [1] * 3 + [2] * 3))
    replay.age_step()
    # q' = q - |q| * rate - penalty -> -1.0 - 0.1 - 0.2 = -1.3, -2.0 - 0.2 - 0.2 = -2.4
    torch.testing.assert_close(replay._quality[0, :3], torch.full((3,), -1.3))
    torch.testing.assert_close(replay._quality[0, 3:6], torch.full((3,), -2.4))
    # unfilled partition 1 is untouched by aging
    assert torch.equal(replay._quality[1], torch.zeros(6))

    # age further until both old episodes drop below newer episodes' initially worse qualities (-3.0, -4.0)
    for _ in range(12):
        replay.age_step()
    assert float(replay._quality[0, :6].max()) < -4.0

    replay.add(_episodic_samples([10, 11, 12, 20, 21, 22], [0] * 6, [0] * 6, [-3.0] * 3 + [-4.0] * 3, [3] * 3 + [4] * 3))
    assert sorted(replay._episode[0, :6].tolist()) == [3, 3, 3, 4, 4, 4]

    # positive and zero quality also degrade monotonically; zero rate & penalty is a no-op
    replay.add(_episodic_samples([30, 31], [1, 1], [1, 1], [2.0, 0.0], [5, 6]))
    replay.age_step()
    torch.testing.assert_close(replay._quality[1, :2], torch.tensor([1.6, -0.2]))

    no_aging = EpisodicQualityReplayBuffer(1, 4, _specs(), quality_aging_rate=0.0, quality_aging_penalty=0.0)
    no_aging.add(_episodic_samples([1.0, 2.0], [0, 0], [0, 0], [-3.5, -3.5], [1, 1]))
    no_aging.age_step()
    torch.testing.assert_close(no_aging._quality[0, :2], torch.tensor([-3.5, -3.5]))


def test_episodic_quality_replay_balanced_sampling():
    replay = EpisodicQualityReplayBuffer(4, 200, _specs())
    with pytest.raises(RuntimeError, match="empty"):
        replay.sample(4)
    # group 0: partition 0 (100 steps, val 0..99) and partition 1 (4 steps, val 100..103)
    # group 1: partition 3 (2 steps, val 200..201); partition 2 is empty
    values = list(range(100)) + [100, 101, 102, 103] + [200, 201]
    partitions = [0] * 100 + [1] * 4 + [3] * 2
    groups = [0] * 104 + [1] * 2
    qualities = [-1.0] * 106
    episodes = [1] * 100 + [2] * 4 + [3] * 2
    replay.add(_episodic_samples(values, partitions, groups, qualities, episodes))
    batch = replay.sample(40_000, generator=torch.Generator().manual_seed(0))
    x0 = batch["x"][:, 0]
    p0_share = (x0 < 100.0).float().mean()
    p1_share = ((x0 >= 100.0) & (x0 < 200.0)).float().mean()
    p3_step0 = (x0 == 200.0).float().mean()
    p3_step1 = (x0 == 201.0).float().mean()
    assert torch.allclose(torch.stack([p0_share, p1_share, p3_step0, p3_step1]), torch.tensor([0.25] * 4), atol=0.02)


def test_episodic_quality_replay_state_dict_round_trip(tmp_path):
    replay = EpisodicQualityReplayBuffer(3, 5, _specs(), quality_aging_rate=0.05, quality_aging_penalty=0.1)
    replay.add(_episodic_samples([1, 2, 3, 10, 11], [0, 0, 0, 2, 2], [0, 0, 0, 1, 1], [-1.0] * 3 + [-0.5] * 2, [7] * 3 + [8] * 2))
    replay.age_step()
    torch.save(replay.state_dict(), tmp_path / "eq_replay.pt")
    restored = EpisodicQualityReplayBuffer(3, 5, _specs(), quality_aging_rate=0.05, quality_aging_penalty=0.1)
    restored.load_state_dict(torch.load(tmp_path / "eq_replay.pt", weights_only=True))
    for name in ("x", "flag"):
        assert torch.equal(restored._buffers[name], replay._buffers[name])
    assert torch.equal(restored._filled, replay._filled)
    assert torch.equal(restored._group, replay._group)
    assert torch.equal(restored._quality, replay._quality)
    assert torch.equal(restored._episode, replay._episode)
    b1 = replay.sample(32, generator=torch.Generator().manual_seed(42))
    b2 = restored.sample(32, generator=torch.Generator().manual_seed(42))
    assert torch.equal(b1["x"], b2["x"]) and torch.equal(b1["flag"], b2["flag"])
    # mismatch fails loudly without mutating target buffer
    with pytest.raises(ValueError):
        EpisodicQualityReplayBuffer(3, 6, _specs()).load_state_dict(replay.state_dict())
    fifo = FifoReplayBuffer(15, _specs())
    with pytest.raises(KeyError):
        restored.load_state_dict(fifo.state_dict())
    assert len(restored) == 5  # untouched after failed load


# -- algorithm -----------------------------------------------------------------------------------


def _algorithm(env, planner_class="MlpContactPlanner", **kwargs):
    obs_format = env.get_obs_format()
    actor_critic = ActorCritic(
        obs_format=obs_format,
        num_actions=env.num_actions,
        actor_hidden_dims=[32],
        critic_hidden_dims=[32],
        activation="elu",
        init_noise_std=1.0,
    )
    size = SMALL_ATTENTION if planner_class == "AttentionContactPlanner" else SMALL_MLP
    options = dict(
        num_learning_epochs=1,
        num_mini_batches=2,
        planner_class_name=planner_class,
        planner_kwargs=dict(num_bodies=env.NUM_BODIES, **PLANNER_INPUTS, **size),
        planner_optimizer_kwargs={"lr": 3e-3},
        planner_batch_size=256,
        planner_accumulation_steps=4,
        planner_min_samples=64,
        planner_replay_capacity=2048,
    )
    options.update(kwargs)
    algorithm = ContactPlannerPPO(actor_critic, **options)
    return algorithm, obs_format


def _runner(env, tmp_path=None, **alg_kwargs):
    algorithm = {
        "class_name": "ContactPlannerPPO",
        "num_learning_epochs": 1,
        "num_mini_batches": 2,
        "planner_class_name": "MlpContactPlanner",
        "planner_kwargs": dict(num_bodies=env.NUM_BODIES, **PLANNER_INPUTS, **SMALL_MLP),
        "planner_optimizer_kwargs": {"lr": 3e-3},
        "planner_batch_size": 256,
        "planner_accumulation_steps": 4,
        "planner_min_samples": 64,
        "planner_replay_capacity": 2048,
        **alg_kwargs,
    }
    cfg = {
        "algorithm": algorithm,
        "policy": {
            "class_name": "ActorCritic",
            "actor_hidden_dims": [32],
            "critic_hidden_dims": [32],
            "activation": "elu",
            "init_noise_std": 1.0,
        },
        "normalizers": {"policy": {"class_name": "EmpiricalNormalization"}},
        "num_steps_per_env": 8,
        "save_interval": 1000,
        "log_interval": 1000,
    }
    return OnPolicyRunner(env, cfg, log_dir=None if tmp_path is None else str(tmp_path), device="cpu")


def test_unknown_planner_option_raises():
    env = FakeContactPlannerEnv()
    with pytest.raises(TypeError, match="planner_num_update"):
        _algorithm(env, planner_num_update=3)


def test_composed_obs_is_normalized_like_the_env_targets_and_gated():
    env = FakeContactPlannerEnv(num_envs=32, gate_probability=0.5)
    algorithm, obs_format = _algorithm(env)
    normalizer = EmpiricalNormalization(10)
    normalizer.update(torch.randn(500, 10) * 2.0 + 3.0)
    algorithm.set_normalizers({"policy": normalizer})
    algorithm.init_storage(env.num_envs, 4, obs_format, env.num_actions)
    _, extras = env.get_observations()
    extra_obs = extras["observations"]
    raw_policy = extra_obs["policy"]
    obs = normalizer.normalize(raw_policy)
    algorithm.act(obs, extra_obs)
    stored = algorithm.transition.observations
    slot, _ = get_obs_slice(obs_format["policy"], "contact_targets")
    planned = algorithm.get_policy_feedback()["planned_contacts"].reshape(env.num_envs, -1)
    gate = extra_obs["contact_source"][:, 0] > 0.5
    assert 0 < int(gate.sum()) < env.num_envs
    # gated envs: the planner's raw targets, normalized with the policy normalizer's statistics of the slot;
    # inverting the normalizer gives back the planner's targets in meters
    torch.testing.assert_close(normalizer.inverse(stored)[gate][:, slot], planned[gate], atol=1e-5, rtol=0)
    torch.testing.assert_close(stored[~gate], obs[~gate])  # the rest keep the env's targets
    torch.testing.assert_close(stored[:, :4], obs[:, :4])  # other components untouched
    assert not torch.equal(stored[gate][:, slot], obs[gate][:, slot])


def test_planner_group_must_not_be_normalized():
    env = FakeContactPlannerEnv()
    algorithm, _ = _algorithm(env)
    with pytest.raises(ValueError, match="planner"):
        algorithm.set_normalizers({"planner": EmpiricalNormalization(10)})


def test_end_to_end_samples_replay_planner_and_feedback(tmp_path):
    torch.manual_seed(0)
    env = FakeContactPlannerEnv(num_envs=32, gate_probability=0.5)
    runner = _runner(env, tmp_path)
    runner.log = lambda locs, *args, **kwargs: None  # tensorboard/CUDA statistics are not under test
    results = []
    update = runner.alg.update

    def recording_update(*args, **kwargs):
        losses, stats = update(*args, **kwargs)
        results.append((dict(losses), dict(stats)))
        return losses, stats

    runner.alg.update = recording_update
    runner.learn(num_learning_iterations=12)
    assert env.iteration_history == list(range(12))
    # feedback reaches the env once per step, before it
    assert len(env.feedback_history) == 12 * 8
    assert set(env.feedback_history[-1]) == {"planned_contacts", "planned_occupancy"}
    # samples go into the replay, the planner trains once there are enough, and its loss falls
    assert results[0][1]["planner_samples_added"] == 8 * env.num_envs
    assert results[-1][1]["planner_replay_size"] == 2048
    planner_losses = [r[0]["planner_loss"] for r in results if "planner_loss" in r[0]]
    assert len(planner_losses) == 12  # 256 samples per iteration > planner_min_samples
    assert float(planner_losses[-1]) < 0.8 * float(planner_losses[0])
    assert os.path.exists(tmp_path / "model_12.pt") and os.path.exists(tmp_path / "planner_replay_latest.pt")


def test_rollout_storage_keeps_the_composed_obs():
    env = FakeContactPlannerEnv(num_envs=16, gate_probability=0.5)
    runner = _runner(env)
    runner.alg.planner.eval()
    obs, extras = env.get_observations()
    extra_obs = extras["observations"]
    obs = runner._prepare_extra_obs(extra_obs)
    gate = extra_obs["contact_source"][:, 0] > 0.5
    runner.rollout_step(obs, extra_obs)
    stored = runner.alg.storage.observations[0]
    slot, _ = get_obs_slice(env.get_obs_format()["policy"], "contact_targets")
    planned = env.feedback_history[0]["planned_contacts"].reshape(env.num_envs, -1)
    normalizer = runner.normalizers["policy"]
    torch.testing.assert_close(normalizer.inverse(stored)[gate][:, slot], planned[gate], atol=1e-5, rtol=0)
    torch.testing.assert_close(stored[~gate], obs[~gate])


def test_checkpoint_round_trip_with_replay_sidecar(tmp_path):
    env = FakeContactPlannerEnv(num_envs=32)
    runner = _runner(env, tmp_path)
    runner.log = lambda locs, *args, **kwargs: None
    runner.learn(num_learning_iterations=3)
    path = str(tmp_path / "model_3.pt")
    reloaded = _runner(env)
    reloaded.load(path)
    for a, b in zip(runner.alg.planner.state_dict().values(), reloaded.alg.planner.state_dict().values()):
        assert torch.equal(a, b)
    assert (
        reloaded.alg.planner_optimizer.state_dict()["state"].keys()
        == runner.alg.planner_optimizer.state_dict()["state"].keys()
    )
    assert len(reloaded.alg.planner_replay) == len(runner.alg.planner_replay) > 0
    assert torch.equal(
        reloaded.alg.planner_replay._buffers["planner_obs"], runner.alg.planner_replay._buffers["planner_obs"]
    )
    # a sidecar written for another checkpoint is not restored
    runner.alg._planner_samples_total += 1
    runner.alg.save_auxiliary(str(tmp_path))
    stale = _runner(env)
    stale.load(path)
    assert len(stale.alg.planner_replay) == 0


def test_stage_transition_from_a_ppo_checkpoint(tmp_path):
    env = FakeContactPlannerEnv(num_envs=16)
    obs_format = env.get_obs_format()
    actor_critic = ActorCritic(obs_format, env.num_actions, [32], [32], "elu", init_noise_std=1.0)
    ppo = PPO(actor_critic, num_learning_epochs=1, num_mini_batches=2)
    stage1 = {**ppo.state_dict(), "iter": 4000, "infos": None, "policy_normalizer_state_dict": {}}
    torch.save(stage1, tmp_path / "model_4000.pt")
    algorithm, _ = _algorithm(env)
    algorithm.init_storage(env.num_envs, 4, obs_format, env.num_actions)
    loaded = torch.load(tmp_path / "model_4000.pt", weights_only=True)
    with pytest.raises(KeyError, match="add_missing_algorithm_state"):
        algorithm.load_state_dict(loaded)
    fresh = {k: v.clone() for k, v in algorithm.planner.state_dict().items()}
    manipulated = ckpt_manipulator.add_missing_algorithm_state(loaded, algorithm.state_dict())
    assert manipulated["iter"] == 0
    algorithm.load_state_dict(manipulated)
    for k, v in algorithm.actor_critic.state_dict().items():
        assert torch.equal(v, actor_critic.state_dict()[k])
    for k, v in algorithm.planner.state_dict().items():
        assert torch.equal(v, fresh[k])
    # a checkpoint of the new stage passes unchanged (resume keeps its iteration)
    resumed = {**algorithm.state_dict(), "iter": 77, "infos": None}
    assert ckpt_manipulator.add_missing_algorithm_state(resumed, algorithm.state_dict())["iter"] == 77


def test_runner_exports_actor_and_planner(tmp_path):
    env = FakeContactPlannerEnv(num_envs=1)
    runner = _runner(env)
    obs, _ = env.get_observations()
    runner.export_as_onnx(obs, str(tmp_path))
    assert {"actor.onnx", "planner.onnx", "policy_normalizer.npz"} <= set(os.listdir(tmp_path))


def test_planner_warmup_and_init_updates_persist_across_checkpoint(tmp_path):
    torch.manual_seed(0)
    env = FakeContactPlannerEnv(num_envs=16)
    opts = dict(
        planner_warmup_iterations=2,
        planner_init_updates=5,
        planner_num_updates=2,
        planner_min_samples=32,
        planner_batch_size=32,
        planner_accumulation_steps=2,
    )
    runner = _runner(env, tmp_path, **opts)
    runner.log = lambda locs, *args, **kwargs: None

    steps_per_iter = []
    orig_step = runner.alg.planner_optimizer.step
    count = [0]

    def counting_step(*args, **kwargs):
        count[0] += 1
        return orig_step(*args, **kwargs)

    runner.alg.planner_optimizer.step = counting_step
    orig_update = runner.alg.update

    def tracking_update(*args, **kwargs):
        count[0] = 0
        out = orig_update(*args, **kwargs)
        steps_per_iter.append(count[0])
        return out

    runner.alg.update = tracking_update
    runner.learn(num_learning_iterations=4)
    # iter 0, 1 < warmup=2 -> 0 updates; iter 2 == warmup -> init_updates=5; iter 3 -> num_updates=2
    assert steps_per_iter == [0, 0, 5, 2]
    assert runner.alg._planner_initialized is True

    ckpt_path = str(tmp_path / "model_4.pt")
    saved = torch.load(ckpt_path, weights_only=True)
    assert saved["planner_initialized"] is True

    # resuming must NOT repeat planner_init_updates
    reloaded = _runner(env, tmp_path, **opts)
    reloaded.log = lambda locs, *args, **kwargs: None
    reloaded.load(ckpt_path)
    assert reloaded.alg._planner_initialized is True

    resumed_steps = []
    orig_step2 = reloaded.alg.planner_optimizer.step
    count2 = [0]

    def counting_step2(*args, **kwargs):
        count2[0] += 1
        return orig_step2(*args, **kwargs)

    reloaded.alg.planner_optimizer.step = counting_step2
    orig_update2 = reloaded.alg.update

    def tracking_update2(*args, **kwargs):
        count2[0] = 0
        out = orig_update2(*args, **kwargs)
        resumed_steps.append(count2[0])
        return out

    reloaded.alg.update = tracking_update2
    reloaded.learn(num_learning_iterations=2)
    assert resumed_steps == [2, 2]


def test_ppo_bootstrap_time_outs_flag():
    torch.manual_seed(0)
    env = FakeContactPlannerEnv(num_envs=4)
    obs_format = env.get_obs_format()
    ac_true = ActorCritic(obs_format, env.num_actions, [16], [16], "elu", init_noise_std=1.0)
    ac_false = ActorCritic(obs_format, env.num_actions, [16], [16], "elu", init_noise_std=1.0)
    ac_false.load_state_dict(ac_true.state_dict())
    # ensure non-zero critic output so bootstrapping changes the stored reward measurably
    with torch.no_grad():
        ac_true.critic[-1].bias.fill_(2.0)
        ac_false.critic[-1].bias.fill_(2.0)

    ppo_true = PPO(ac_true, gamma=0.95, bootstrap_time_outs=True)
    ppo_false = PPO(ac_false, gamma=0.95, bootstrap_time_outs=False)
    ppo_true.init_storage(4, 2, obs_format, env.num_actions)
    ppo_false.init_storage(4, 2, obs_format, env.num_actions)

    obs, extras = env.get_observations()
    extra_obs = extras["observations"]
    ppo_true.act(obs, extra_obs)
    ppo_false.act(obs, extra_obs)
    values = ppo_true.transition.values.clone()
    assert torch.all(values.abs() > 0.1)

    rewards = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    time_outs = torch.tensor([True, False, True, False])
    dones = time_outs.float()
    infos_t = {"observations": extra_obs, "time_outs": time_outs.clone()}
    infos_f = {"observations": extra_obs, "time_outs": time_outs.clone()}
    ppo_true.process_env_step(rewards, dones, infos_t, obs, extra_obs)
    ppo_false.process_env_step(rewards, dones, infos_f, obs, extra_obs)

    expected_boot = rewards + 0.95 * values * time_outs.unsqueeze(1)
    torch.testing.assert_close(ppo_true.storage.rewards[0], expected_boot)
    torch.testing.assert_close(ppo_false.storage.rewards[0], rewards)
    assert not torch.allclose(ppo_true.storage.rewards[0], ppo_false.storage.rewards[0])

    # ContactPlannerPPO forwards bootstrap_time_outs cleanly
    planner_alg, _ = _algorithm(env, bootstrap_time_outs=False)
    assert planner_alg.bootstrap_time_outs is False


def test_ddp_context_normalizer_syncs_every_step_during_init_burst(monkeypatch):
    torch.manual_seed(0)
    env = FakeContactPlannerEnv(num_envs=16)
    runner = _runner(
        env,
        planner_init_updates=5,
        planner_num_updates=2,
        planner_min_samples=16,
        planner_batch_size=16,
        planner_accumulation_steps=2,
    )
    assert runner.alg.planner.context_normalizer is not None

    # Populate replay via one rollout
    obs, extras = env.get_observations()
    extra_obs = extras["observations"]
    obs = runner._prepare_extra_obs(extra_obs)
    for _ in range(4):
        obs, extra_obs, _, _, _ = runner.rollout_step(obs, extra_obs)
    runner.alg.compute_returns(extra_obs)

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None: None)

    sync_calls = [0]

    def counting_sync():
        sync_calls[0] += 1

    monkeypatch.setattr(runner.alg.planner.context_normalizer, "sync_across_processes", counting_sync)

    # First ready iteration runs planner_init_updates=5 -> 5 normalizer syncs (1 per optimizer step)
    runner.alg.update(0)
    assert sync_calls[0] == 5

    # Next iteration runs planner_num_updates=2 -> 2 normalizer syncs
    for _ in range(4):
        obs, extra_obs, _, _, _ = runner.rollout_step(obs, extra_obs)
    runner.alg.compute_returns(extra_obs)
    sync_calls[0] = 0
    runner.alg.update(1)
    assert sync_calls[0] == 2


def test_stage1_to_stage2_bursts_once_while_preclean_stage2_resume_preserves_iter(tmp_path):
    torch.manual_seed(0)
    env = FakeContactPlannerEnv(num_envs=16)
    obs_format = env.get_obs_format()
    stage2_opts = dict(
        planner_init_updates=5,
        planner_num_updates=2,
        planner_min_samples=16,
        planner_batch_size=16,
        planner_accumulation_steps=2,
    )

    def _run_and_count_steps(runner, n_iters):
        steps = []
        orig_step = runner.alg.planner_optimizer.step
        count = [0]

        def counting_step(*args, **kwargs):
            count[0] += 1
            return orig_step(*args, **kwargs)

        runner.alg.planner_optimizer.step = counting_step
        orig_update = runner.alg.update

        def tracking_update(*args, **kwargs):
            count[0] = 0
            out = orig_update(*args, **kwargs)
            steps.append(count[0])
            return out

        runner.alg.update = tracking_update
        runner.learn(num_learning_iterations=n_iters)
        return steps

    # 1) Stage-1 PPO checkpoint (no planner) -> Stage-2: resets iter=0 and runs planner_init_updates once
    ac1 = ActorCritic(obs_format, env.num_actions, [32], [32], "elu", init_noise_std=1.0)
    ppo1 = PPO(ac1, num_learning_epochs=1, num_mini_batches=2)
    stage1_ckpt = {**ppo1.state_dict(), "iter": 4000, "infos": None}

    runner_s2 = _runner(env, tmp_path / "s2", **stage2_opts)
    runner_s2.log = lambda locs, *args, **kwargs: None
    manipulated_s1 = ckpt_manipulator.add_missing_algorithm_state(stage1_ckpt, runner_s2.alg.state_dict())
    assert manipulated_s1["iter"] == 0
    assert manipulated_s1["planner_initialized"] is False
    runner_s2.alg.load_state_dict(manipulated_s1)
    runner_s2.current_learning_iteration = manipulated_s1["iter"]
    assert runner_s2.alg._planner_initialized is False
    assert _run_and_count_steps(runner_s2, 2) == [5, 2]

    # 2) Pre-clean Stage-2 checkpoint (has planner_state_dict, lacks planner_initialized):
    #    add_missing_algorithm_state must preserve iter and NOT re-run planner_init_updates
    preclean_ckpt = {**runner_s2.alg.state_dict(), "iter": 77, "infos": None}
    preclean_ckpt.pop("planner_initialized")

    runner_resumed = _runner(env, tmp_path / "s2_resume", **stage2_opts)
    runner_resumed.log = lambda locs, *args, **kwargs: None
    manipulated_s2 = ckpt_manipulator.add_missing_algorithm_state(preclean_ckpt, runner_resumed.alg.state_dict())
    assert manipulated_s2["iter"] == 77
    assert "planner_initialized" not in manipulated_s2
    runner_resumed.alg.load_state_dict(manipulated_s2)
    runner_resumed.current_learning_iteration = manipulated_s2["iter"]
    assert runner_resumed.alg._planner_initialized is True
    assert _run_and_count_steps(runner_resumed, 2) == [2, 2]


@pytest.mark.parametrize("cls", [AttentionContactPlanner, MlpContactPlanner])
def test_compute_loss_sanitizes_nan_in_invalid_target_pos(cls):
    torch.manual_seed(0)
    env = FakeContactPlannerEnv(num_envs=8)
    planner = _planner(cls, env)
    obs = env.get_observations()[1]["observations"]["planner"]
    target_pos, valid = env.labels(env.points_z, env.proprio)
    valid = valid.clone()
    valid[:, 0] = True
    valid[:, 1] = False

    finite_targets = target_pos.clone()
    finite_targets[:, 1] = 0.0
    planner.eval()
    ref_losses, ref_stats = planner.compute_loss(obs, finite_targets, valid)

    nan_targets = target_pos.clone()
    nan_targets[:4, 1] = float("nan")
    nan_targets[4:, 1] = float("inf")
    nan_losses, nan_stats = planner.compute_loss(obs, nan_targets, valid)

    for k in ("affordance_loss", "occupancy_loss", "loss"):
        assert torch.isfinite(nan_losses[k])
        torch.testing.assert_close(nan_losses[k], ref_losses[k])
    for k in ("top1_error", "occupancy_accuracy"):
        assert torch.isfinite(nan_stats[k])
        torch.testing.assert_close(nan_stats[k], ref_stats[k])

    planner.zero_grad()
    nan_losses["loss"].backward()
    for p in planner.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_ame2_image_encoder_sanitizes_nan_and_inf_depth():
    from instinct_rl.modules.ame2 import AME2ImageEncoder

    torch.manual_seed(0)
    segments = OrderedDict({"proprio": (6,), "depth": (1, 5, 6)})
    enc = AME2ImageEncoder(
        segments,
        ["proprio", "depth"],
        "depth",
        num_heads=4,
        local_dim=8,
        global_dim=8,
        prop_dim=8,
        hidden_size=16,
    )
    x_clean = torch.randn(4, 6 + 30)
    x_dirty = x_clean.clone()
    x_dirty[0, 6] = float("nan")
    x_dirty[1, 7] = float("inf")
    x_dirty[2, 8] = float("-inf")
    x_zeroed = x_clean.clone()
    x_zeroed[0, 6] = 0.0
    x_zeroed[1, 7] = 0.0
    x_zeroed[2, 8] = 0.0

    out_dirty = enc(x_dirty)
    out_zeroed = enc(x_zeroed)
    assert torch.isfinite(out_dirty).all()
    torch.testing.assert_close(out_dirty, out_zeroed)

    out_dirty.sum().backward()
    for p in enc.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_eval_mode_sets_planner_eval_and_export_restores_training_and_moves_extra_obs(tmp_path, monkeypatch):
    env = FakeContactPlannerEnv(num_envs=1)
    runner = _runner(env)

    # eval_mode() switches both actor_critic and planner to eval mode
    runner.train_mode()
    runner.alg.planner.train()
    assert runner.alg.planner.training is True
    runner.eval_mode()
    assert runner.alg.actor_critic.training is False
    assert runner.alg.planner.training is False

    # ContactPlanner.export_as_onnx restores training mode on normal return AND on exception
    planner = runner.alg.planner
    obs_planner = env.get_observations()[1]["observations"]["planner"]
    planner.train()
    planner.export_as_onnx(obs_planner, str(tmp_path))
    assert planner.training is True

    def failing_export(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(torch.onnx, "export", failing_export)
    planner.train()
    with pytest.raises(RuntimeError, match="boom"):
        planner.export_as_onnx(obs_planner, str(tmp_path))
    assert planner.training is True

    # OnPolicyRunner.export_as_onnx moves extra_obs tensors to self.device before calling alg.export_as_onnx
    seen = {}

    def spy_export(obs_in, extra_obs_in, export_dir):
        seen["extra_obs"] = extra_obs_in

    moved_devices = []
    orig_to = torch.Tensor.to

    def recording_to(self_t, *args, **kwargs):
        if args and isinstance(args[0], (str, torch.device)):
            moved_devices.append(str(args[0]))
        return orig_to(self_t, *args, **kwargs)

    monkeypatch.setattr(runner.alg, "export_as_onnx", spy_export)
    monkeypatch.setattr(torch.Tensor, "to", recording_to)
    obs, _ = env.get_observations()
    runner.export_as_onnx(obs, str(tmp_path))
    assert "planner" in seen["extra_obs"]
    assert "cpu" in moved_devices
