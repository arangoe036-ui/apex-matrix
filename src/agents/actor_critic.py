"""Gaussian Actor and centralized Critic for continuous Apex Matrix control.

MAPPO is centralized training with decentralized execution: the actor sees only
the acting agent's local observation, while the critic sees the global state.
The two therefore own separate trunks. Hanging a value head off the actor trunk
-- which is fed local observations -- is IPPO, not MAPPO, so the split is the
whole point rather than a stylistic preference.

:class:`ActorCritic` survives as a thin container over both, so call sites carry
one object. ``act`` consumes local observations; ``evaluate_actions``
additionally takes the global state, because values no longer come from local
observations.

Sampling uses ``torch.distributions.Normal``. ``act`` returns the **raw**
Gaussian draw together with the log-probability of that same draw, so the pair is
always self-consistent: a caller that stores it gets an importance ratio of
exactly 1 before the policy moves. Bounding the action is the caller's job at the
point of use -- ``ApexMatrixEnv._marshal_actions`` clips incoming actions into
``[-1, 1]``, and :meth:`ActorCritic.act_from_observations` clips explicitly
because it advertises env-ready actions.

Returning ``raw.clamp(...)`` alongside ``log_prob(raw)``, which this module did
until Milestone 2, breaks that pairing. At the committed
``log_std_init = -0.5``, **34.15%** of 4-channel samples have at least one clamped
channel and the implied first-epoch importance ratio reaches order **1e5**
(20,000 samples under ``torch.manual_seed(0)``; the ratio maximum is a tail
statistic and grows with the sample, the fraction does not --
``scripts/f10_sample_statistics.py``). PPO built on that pair reports
``approx_kl = 0.948`` with ``clip_fraction = 0.300`` on the first minibatch of the
first iteration of ``configs/exp1_predators_vs_frozen_prey.yaml`` -- 500 of that
iteration's 4,000 predator transitions, the first of 80 minibatches -- where the
only correct value for both is 0 (``scripts/f10_first_minibatch.py``).

Every tensor-producing entry point honours ``device``, defaulting to CUDA when
it is available.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.distributions import Normal

# 8 self state + 80 raycast + 48 local density + 8 global signals + an 8-wide identity
# one-hot + 3 reproduction floats. Mirrors ``src.envs.observation.OBS_DIM``, which is
# the authority;
# ``test_network_widths_match_the_environment`` pins the two together.
#
# 120 through Milestone 5, 136 as of Milestone 6 -- the density block carries five
# fields per neighbour rather than three, because through Milestone 5 it said where a
# teammate stood and nothing about where it was going, while the centralized critic
# below has read ``vx, vy`` per roster slot since Milestone 3c -- and 144 as of
# Milestone 8, which appends the acting agent's own slot within its own team. Four
# Predators running this one network were previously the same function of the same
# observation, so they could not hold complementary roles in the same moment.
#
# 155 as of Milestone 9, in two places rather than one: the density block gains a sixth
# field per neighbour, that neighbour's **sex**, without which an agent cannot tell a
# mate from a rival and mating is unlearnable; and three floats are appended for the
# agent's **own** sex, pregnancy and gestation progress, without which a female slowed
# by carrying cannot perceive that she is carrying.
OBS_DIM = 155
# Nine floats per agent over the default 4 predator + 8 prey roster, plus the 8
# shared global signals. Mirrors ``src.envs.observation.global_state_dim``.
# Widened in Milestone 3c, when the centralized state gained every agent's health,
# **unchanged by Milestone 6** -- the critic already had the motion the actor was
# missing, which is the asymmetry that milestone closes from the actor's side only --
# and widened again in Milestone 9, which gives it sex and gestation for the reason 3c
# gave it health: a state the critic cannot represent is a state it cannot value.
#
# **Read this as the default roster's width, never as the arena's.** Reproduction sizes
# the roster from ``num_predators + extra_predator_slots``, so an arm with dormant slots
# has a wider state and ``MAPPOTrainer`` takes it from ``global_state_dim`` rather than
# from here.
STATE_DIM = 116
ACTION_DIM = 4
HIDDEN_DIM = 256
LOG_STD_INIT = -0.5
LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
ACTION_LOW = -1.0
ACTION_HIGH = 1.0


def default_device() -> torch.device:
    """Return CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batch_observations(
    observations: dict[str, NDArray[np.float32]],
    device: torch.device | None = None,
) -> tuple[Tensor, list[str]]:
    """Stack a PettingZoo observation dict into a batch tensor.

    Args:
        observations: Mapping of agent id to a ``(144,)`` observation.
        device: Target device; defaults to :func:`default_device`.

    Returns:
        ``(batch, agent_ids)`` where ``batch`` has shape ``(n_agents, 144)`` and
        ``agent_ids`` gives the row order.
    """
    device = device or default_device()
    agent_ids = list(observations)
    if not agent_ids:
        return torch.zeros((0, OBS_DIM), dtype=torch.float32, device=device), agent_ids
    stacked = np.stack([observations[agent_id] for agent_id in agent_ids])
    return torch.as_tensor(stacked, dtype=torch.float32, device=device), agent_ids


def _init_layer(layer: nn.Linear, gain: float = np.sqrt(2.0)) -> nn.Linear:
    """Orthogonally initialise ``layer`` in place and return it."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _trunk(input_dim: int, hidden_dim: int) -> nn.Sequential:
    """Return the shared two-layer tanh trunk used by both networks."""
    return nn.Sequential(
        _init_layer(nn.Linear(input_dim, hidden_dim)),
        nn.Tanh(),
        _init_layer(nn.Linear(hidden_dim, hidden_dim)),
        nn.Tanh(),
    )


class Actor(nn.Module):
    """Decentralized Gaussian policy over a single agent's local observation."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = HIDDEN_DIM,
        log_std_init: float = LOG_STD_INIT,
        device: torch.device | None = None,
    ) -> None:
        """Build the trunk and policy head. There is deliberately no value head.

        Args:
            obs_dim: Local observation width.
            action_dim: Number of continuous action channels.
            hidden_dim: Width of both trunk layers.
            log_std_init: Initial value of the learnable log standard deviation.
            device: Target device; defaults to :func:`default_device`.
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.trunk = _trunk(obs_dim, hidden_dim)
        self.policy_head = _init_layer(nn.Linear(hidden_dim, action_dim), gain=0.01)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(log_std_init)))
        self.to(device or default_device())

    @property
    def device(self) -> torch.device:
        """Return the device the parameters currently live on."""
        return self.log_std.device

    def forward(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(mean, std)`` for a batch of local observations.

        The mean is squashed through ``tanh`` so it always lies inside the
        action bounds, and the log standard deviation is clamped for numerical
        stability.
        """
        features = self.trunk(observations)
        mean = torch.tanh(self.policy_head(features))
        log_std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std.exp().expand_as(mean)

    def distribution(self, observations: Tensor) -> Normal:
        """Return the action distribution for ``observations``."""
        mean, std = self(observations)
        return Normal(mean, std)

    @torch.no_grad()
    def act(
        self, observations: Tensor, deterministic: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Sample an action together with the log-probability of *that* action.

        The action returned is the raw Gaussian draw and is deliberately not
        clamped. Clamping here while reporting the log-probability of the
        unclamped draw makes the pair inconsistent, so
        any caller storing it for a later importance ratio gets a first-epoch
        ratio that is not 1 even though the policy has not moved. The arena
        clips incoming actions itself, so returning the raw draw changes nothing
        the environment sees.

        Returns:
            ``(actions, log_probs)``. ``actions`` has shape
            ``(batch, action_dim)`` and is unbounded by design; ``log_probs`` is
            summed over channels, shape ``(batch,)``. Under ``deterministic``
            the action is the ``tanh``-squashed mean and so is already inside
            the action bounds.
        """
        distribution = self.distribution(observations)
        raw = distribution.mean if deterministic else distribution.sample()
        return raw, distribution.log_prob(raw).sum(dim=-1)

    def evaluate_actions(
        self, observations: Tensor, actions: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return ``(log_probs, entropy)`` for stored actions, both ``(batch,)``."""
        distribution = self.distribution(observations)
        log_prob = distribution.log_prob(actions).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        return log_prob, entropy


class Critic(nn.Module):
    """Centralized value network over the global state.

    Its input is :func:`src.envs.observation.build_global_state`, not any single
    agent's observation. That is what makes the algorithm MAPPO rather than
    IPPO.
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden_dim: int = HIDDEN_DIM,
        device: torch.device | None = None,
    ) -> None:
        """Build the critic trunk and scalar value head.

        Args:
            state_dim: Global state width.
            hidden_dim: Width of both trunk layers.
            device: Target device; defaults to :func:`default_device`.
        """
        super().__init__()
        self.state_dim = state_dim
        self.trunk = _trunk(state_dim, hidden_dim)
        self.value_head = _init_layer(nn.Linear(hidden_dim, 1), gain=1.0)
        self.to(device or default_device())

    @property
    def device(self) -> torch.device:
        """Return the device the parameters currently live on."""
        return self.value_head.weight.device

    def forward(self, states: Tensor) -> Tensor:
        """Return the scalar value of each global state, shape ``(batch,)``."""
        return self.value_head(self.trunk(states)).squeeze(-1)


class ActorCritic(nn.Module):
    """Thin container pairing a decentralized actor with a centralized critic."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = HIDDEN_DIM,
        log_std_init: float = LOG_STD_INIT,
        device: torch.device | None = None,
    ) -> None:
        """Build both networks on the same device.

        Args:
            obs_dim: Local observation width consumed by the actor.
            state_dim: Global state width consumed by the critic.
            action_dim: Number of continuous action channels.
            hidden_dim: Width of every trunk layer.
            log_std_init: Initial value of the learnable log standard deviation.
            device: Target device; defaults to :func:`default_device`.
        """
        super().__init__()
        device = device or default_device()
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.actor = Actor(obs_dim, action_dim, hidden_dim, log_std_init, device)
        self.critic = Critic(state_dim, hidden_dim, device)

    @property
    def device(self) -> torch.device:
        """Return the device the parameters currently live on."""
        return self.actor.device

    @property
    def log_std(self) -> nn.Parameter:
        """Return the actor's learnable log standard deviation."""
        return self.actor.log_std

    def forward(
        self, observations: Tensor, states: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(mean, std, value)`` for local observations and global states.

        Args:
            observations: Local observations, shape ``(batch, obs_dim)``.
            states: Global states, shape ``(batch, state_dim)``.

        Returns:
            Action mean and standard deviation, both ``(batch, action_dim)``,
            plus the centralized state value of shape ``(batch,)``.
        """
        mean, std = self.actor(observations)
        return mean, std, self.critic(states)

    def distribution(self, observations: Tensor) -> Normal:
        """Return the action distribution for ``observations``."""
        return self.actor.distribution(observations)

    @torch.no_grad()
    def act(
        self, observations: Tensor, deterministic: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Sample actions from local observations, shape-preserving.

        Returns the raw ``(actions, log_probs)`` pair from :meth:`Actor.act`;
        see that method for why the action is not clamped. Values are
        deliberately absent: they are a function of the global state, which
        execution-time actors do not see. Call :meth:`value` with the state.
        """
        return self.actor.act(observations, deterministic=deterministic)

    @torch.no_grad()
    def value(self, states: Tensor) -> Tensor:
        """Return centralized values for ``states`` without tracking gradients."""
        return self.critic(states)

    def evaluate_actions(
        self, observations: Tensor, states: Tensor, actions: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Score stored actions for a MAPPO update.

        Args:
            observations: Local observations, shape ``(batch, obs_dim)``.
            states: Global states, shape ``(batch, state_dim)``.
            actions: Actions taken, shape ``(batch, action_dim)``.

        Returns:
            ``(log_probs, entropy, values)`` each of shape ``(batch,)``.
        """
        log_prob, entropy = self.actor.evaluate_actions(observations, actions)
        return log_prob, entropy, self.critic(states)

    @torch.no_grad()
    def act_from_observations(
        self,
        observations: dict[str, NDArray[np.float32]],
        deterministic: bool = False,
    ) -> dict[str, NDArray[np.float32]]:
        """Map a PettingZoo observation dict to an action dict.

        Args:
            observations: Mapping of agent id to a ``(144,)`` observation.
            deterministic: Return distribution means instead of samples.

        Returns:
            Mapping of agent id to a ``(4,)`` float32 action, clipped into the
            action bounds so the dict is directly acceptable to ``env.step``.

        The log-probabilities are dropped here rather than returned, precisely
        because clipping severs the ``(action, log_prob)`` pair. A caller that
        needs them for a PPO ratio must use :meth:`act` and store the raw draw.
        """
        batch, agent_ids = batch_observations(observations, self.device)
        if not agent_ids:
            return {}
        actions, _ = self.act(batch, deterministic=deterministic)
        clipped = actions.clamp(ACTION_LOW, ACTION_HIGH)
        return dict(zip(agent_ids, clipped.cpu().numpy().astype(np.float32)))
