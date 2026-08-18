"""Actor-Critic tests: shapes, numerical stability, gradients and device use."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.agents.actor_critic import (
    ACTION_DIM,
    LOG_STD_MAX,
    LOG_STD_MIN,
    OBS_DIM,
    STATE_DIM,
    ActorCritic,
    batch_observations,
    default_device,
)
from src.envs.core_env import ApexMatrixEnv
from src.envs.observation import OBS_DIM as ENV_OBS_DIM
from src.envs.observation import global_state_dim

BATCH = 12
SEED = 7


@pytest.fixture
def policy() -> ActorCritic:
    """Return a freshly initialised policy on the default device."""
    torch.manual_seed(SEED)
    return ActorCritic()


@pytest.fixture
def observations(policy: ActorCritic) -> torch.Tensor:
    """Return a random local observation batch on the policy device."""
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    sample = torch.rand((BATCH, OBS_DIM), generator=generator) * 2.0 - 1.0
    return sample.to(policy.device)


@pytest.fixture
def states(policy: ActorCritic) -> torch.Tensor:
    """Return a random global state batch on the policy device."""
    generator = torch.Generator(device="cpu").manual_seed(SEED + 1)
    sample = torch.rand((BATCH, STATE_DIM), generator=generator) * 2.0 - 1.0
    return sample.to(policy.device)


def test_network_widths_match_the_environment() -> None:
    """The hardcoded network widths track the environment's real contract."""
    environment = ApexMatrixEnv()
    assert OBS_DIM == ENV_OBS_DIM
    assert STATE_DIM == global_state_dim(len(environment.possible_agents))
    assert environment.state_space.shape == (STATE_DIM,)
    assert environment.observation_space("predator_0").shape == (OBS_DIM,)


def test_critic_is_centralized_rather_than_local(
    policy: ActorCritic, states: torch.Tensor
) -> None:
    """The value head hangs off its own trunk over global state -- MAPPO, not IPPO."""
    assert not hasattr(policy.actor, "value_head")
    assert policy.actor.trunk[0].in_features == OBS_DIM
    assert policy.critic.trunk[0].in_features == STATE_DIM
    assert policy.critic.trunk is not policy.actor.trunk

    baseline = policy.critic(states)
    shifted = policy.critic(-states)
    assert baseline.shape == (BATCH,)
    assert not torch.allclose(baseline, shifted)


def test_actor_output_ignores_the_global_state(
    policy: ActorCritic, observations: torch.Tensor, states: torch.Tensor
) -> None:
    """Decentralized execution: actions depend on local observations only."""
    first, _, _ = policy(observations, states)
    second, _, _ = policy(observations, -states)
    torch.testing.assert_close(first, second)


def test_forward_returns_mean_std_and_value(
    policy: ActorCritic, observations: torch.Tensor, states: torch.Tensor
) -> None:
    """Forward yields per-channel mean and std plus a scalar value."""
    mean, std, value = policy(observations, states)
    assert mean.shape == (BATCH, ACTION_DIM)
    assert std.shape == (BATCH, ACTION_DIM)
    assert value.shape == (BATCH,)
    assert torch.isfinite(mean).all()
    assert torch.isfinite(std).all()
    assert torch.isfinite(value).all()
    assert (std > 0.0).all()


def test_mean_is_squashed_into_the_action_bounds(
    policy: ActorCritic, observations: torch.Tensor, states: torch.Tensor
) -> None:
    """The tanh-squashed mean can never leave [-1, 1]."""
    mean, _, _ = policy(observations, states)
    assert mean.min() >= -1.0
    assert mean.max() <= 1.0


def test_act_returns_the_action_whose_log_prob_it_reports(
    policy: ActorCritic, observations: torch.Tensor, states: torch.Tensor
) -> None:
    """The ``(action, log_prob)`` pair from ``act`` is self-consistent.

    This is a real defect, at its source. ``act`` used to clamp its sample into
    ``[-1, 1]`` and return the log-probability of the **unclamped** draw. Nothing
    about that pair's shapes, finiteness or bounds looks wrong -- the test that
    stood here asserted exactly those three things and passed -- but a caller
    storing it for a PPO importance ratio gets a first-epoch ratio reaching order
    **1e5** (100,885.9 over 20,000 samples under ``torch.manual_seed(0)``, from
    ``scripts/f10_sample_statistics.py``; it is a tail statistic and grows with
    the sample) where the only correct value is 1. Re-evaluating the returned
    action under the same unmoved policy is the assertion that catches it.
    """
    torch.manual_seed(SEED)
    actions, log_probs = policy.act(observations)
    assert actions.shape == (BATCH, ACTION_DIM)
    assert log_probs.shape == (BATCH,)
    assert torch.isfinite(log_probs).all()
    assert not actions.requires_grad

    rescored, _, _ = policy.evaluate_actions(observations, states, actions)
    torch.testing.assert_close(log_probs, rescored, rtol=0.0, atol=1e-6)
    ratio = (rescored - log_probs).exp()
    torch.testing.assert_close(ratio, torch.ones_like(ratio), rtol=0.0, atol=1e-6)

    # The returned action is the raw Gaussian draw, and at the committed
    # ``log_std_init = -0.5`` a batch this size reliably carries channels outside
    # the bounds. That is deliberate, not a leak: the arena clips incoming
    # actions and :meth:`act_from_observations` clips explicitly, so nothing
    # downstream sees an out-of-range action while the stored pair stays exact.
    assert float(actions.abs().max()) > 1.0


def test_value_scores_global_states_without_gradients(
    policy: ActorCritic, states: torch.Tensor
) -> None:
    """Rollout-time values come from the state, detached from the graph."""
    values = policy.value(states)
    assert values.shape == (BATCH,)
    assert torch.isfinite(values).all()
    assert not values.requires_grad


def test_deterministic_act_is_repeatable(
    policy: ActorCritic, observations: torch.Tensor
) -> None:
    """Deterministic action selection returns the mean every time."""
    first, _ = policy.act(observations, deterministic=True)
    second, _ = policy.act(observations, deterministic=True)
    torch.testing.assert_close(first, second)


def test_stochastic_act_varies_between_calls(
    policy: ActorCritic, observations: torch.Tensor
) -> None:
    """Sampling actually samples: two draws differ."""
    torch.manual_seed(SEED)
    first, _ = policy.act(observations)
    second, _ = policy.act(observations)
    assert not torch.allclose(first, second)


def test_evaluate_actions_returns_log_prob_entropy_and_value(
    policy: ActorCritic, observations: torch.Tensor, states: torch.Tensor
) -> None:
    """Scoring stored actions gives MAPPO the three quantities it needs."""
    actions, _ = policy.act(observations)
    log_probs, entropy, values = policy.evaluate_actions(observations, states, actions)
    assert log_probs.shape == (BATCH,)
    assert entropy.shape == (BATCH,)
    assert values.shape == (BATCH,)
    assert torch.isfinite(log_probs).all()
    assert torch.isfinite(entropy).all()
    assert (entropy > 0.0).all()


def test_no_nans_for_extreme_inputs(policy: ActorCritic) -> None:
    """Saturated, zero and huge inputs all keep the forward pass finite."""
    magnitudes = [0.0, 1.0, -1.0, 1e6, -1e6]
    for magnitude in magnitudes:
        observation = torch.full((BATCH, OBS_DIM), magnitude, device=policy.device)
        state = torch.full((BATCH, STATE_DIM), magnitude, device=policy.device)
        mean, std, value = policy(observation, state)
        actions, log_probs = policy.act(observation)
        for tensor in (mean, std, value, actions, log_probs):
            assert torch.isfinite(tensor).all()
            assert not torch.isnan(tensor).any()


def test_log_std_stays_clamped_after_a_bad_update(policy: ActorCritic) -> None:
    """Clamping the log std keeps the distribution usable after wild updates."""
    zeros = torch.zeros((1, OBS_DIM), device=policy.device)

    with torch.no_grad():
        policy.log_std.fill_(50.0)
    _, std = policy.actor(zeros)
    assert torch.isfinite(std).all()
    assert float(std.detach().max()) == pytest.approx(
        float(np.exp(LOG_STD_MAX)), rel=1e-5
    )

    with torch.no_grad():
        policy.log_std.fill_(-50.0)
    _, std = policy.actor(zeros)
    assert (std > 0.0).all()
    assert float(std.detach().min()) == pytest.approx(
        float(np.exp(LOG_STD_MIN)), rel=1e-5
    )


def test_gradients_flow_and_are_finite(
    policy: ActorCritic, observations: torch.Tensor, states: torch.Tensor
) -> None:
    """A surrogate loss produces finite gradients on actor and critic alike."""
    actions, _ = policy.act(observations)
    log_probs, entropy, values = policy.evaluate_actions(observations, states, actions)
    loss = -(log_probs.mean() + 0.01 * entropy.mean()) + values.pow(2).mean()
    loss.backward()

    for name, parameter in policy.named_parameters():
        assert parameter.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(parameter.grad).all(), f"{name} has non-finite gradient"
    for module, label in ((policy.actor, "actor"), (policy.critic, "critic")):
        assert any(
            float(parameter.grad.abs().sum()) > 0.0 for parameter in module.parameters()
        ), f"{label} received only zero gradients"


def test_cuda_is_live_and_can_launch_a_kernel_on_this_gpu(
    policy: ActorCritic,
) -> None:
    """The installed wheel is a CUDA build and this GPU can actually run a kernel.

    ``is_available()`` alone is not enough: it returns True for a wheel that
    carries no kernel image for this architecture, so the matmul below is the
    part that proves Blackwell (sm_120) is supported. This test must fail on a
    CPU-only wheel -- that is its entire purpose.
    """
    assert (
        torch.cuda.is_available()
    ), "CUDA unavailable: a CPU-only torch wheel is installed"
    assert (
        torch.version.cuda is not None
    ), f"torch {torch.__version__} carries no CUDA runtime"

    device = torch.device("cuda")
    left = torch.randn((512, 512), device=device)
    product = left @ left
    assert product.device.type == "cuda"
    assert torch.isfinite(product).all()

    assert default_device().type == "cuda"
    assert policy.device.type == "cuda"
    for parameter in policy.parameters():
        assert parameter.device.type == "cuda"


def test_batch_observations_preserves_agent_order() -> None:
    """Stacking an observation dict keeps a row order matching its keys."""
    observations = {
        f"prey_{index}": np.full(OBS_DIM, index, dtype=np.float32) for index in range(3)
    }
    batch, agent_ids = batch_observations(observations)
    assert agent_ids == list(observations)
    assert batch.shape == (3, OBS_DIM)
    for row, agent_id in enumerate(agent_ids):
        np.testing.assert_allclose(
            batch[row].cpu().numpy(), observations[agent_id], atol=0.0
        )


def test_batch_observations_handles_an_empty_dict() -> None:
    """An empty population yields an empty batch rather than an error."""
    batch, agent_ids = batch_observations({})
    assert agent_ids == []
    assert batch.shape == (0, OBS_DIM)


def test_multi_agent_rollout_through_the_environment() -> None:
    """A full MARL loop runs: local observations in, actions out, centralized values.

    This is the Milestone 1 objective end to end -- multi-agent policy execution
    against the real environment -- now with the critic scoring the global state
    returned by ``env.state()`` rather than any single agent's observation.
    """
    environment = ApexMatrixEnv(max_cycles=64)
    observations, _ = environment.reset(seed=SEED)
    torch.manual_seed(SEED)
    policy = ActorCritic()

    for _ in range(30):
        if not environment.agents:
            break
        batch, agent_ids = batch_observations(observations, policy.device)
        assert batch.shape == (len(agent_ids), OBS_DIM)
        assert torch.isfinite(batch).all()

        state = torch.as_tensor(
            environment.state(), dtype=torch.float32, device=policy.device
        ).unsqueeze(0)
        assert state.shape == (1, STATE_DIM)

        # Raw actions, exactly as the trainer stores them; the arena clips them
        # into its Box in ``_marshal_actions``.
        actions, log_probs = policy.act(batch)
        values = policy.value(state)
        assert torch.isfinite(actions).all()
        assert torch.isfinite(log_probs).all()
        assert torch.isfinite(values).all()

        action_dict = dict(zip(agent_ids, actions.cpu().numpy().astype(np.float32)))
        observations, rewards, terminations, truncations, _ = environment.step(
            action_dict
        )
        for agent_id, observation in observations.items():
            assert environment.observation_space(agent_id).contains(observation)
        assert all(np.isfinite(reward) for reward in rewards.values())
        assert set(terminations) == set(truncations)


def test_act_from_observations_returns_env_ready_actions() -> None:
    """The dict-in/dict-out helper produces actions the env accepts directly."""
    environment = ApexMatrixEnv(max_cycles=16)
    observations, _ = environment.reset(seed=SEED)
    torch.manual_seed(SEED)
    policy = ActorCritic()

    torch.manual_seed(SEED)
    actions = policy.act_from_observations(observations)
    assert set(actions) == set(environment.agents)
    for agent_id, action in actions.items():
        assert action.shape == (ACTION_DIM,)
        assert action.dtype == np.float32
        assert environment.action_space(agent_id).contains(action)
    environment.step(actions)
    assert policy.act_from_observations({}) == {}

    # The clip above is load-bearing, not decoration: the same draw taken through
    # ``act`` leaves the bounds. ``act`` keeps the raw sample so its log-prob
    # stays valid; this helper advertises env-ready actions and so clips.
    torch.manual_seed(SEED)
    batch, _ = batch_observations(observations, policy.device)
    raw, _ = policy.act(batch)
    assert float(raw.abs().max()) > 1.0
