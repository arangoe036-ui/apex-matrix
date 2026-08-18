"""Fixed-size GPU rollout storage and Generalized Advantage Estimation.

One :class:`TeamRolloutBuffer` per team. Predator and Prey have opposed
returns, so they never share storage any more than they share weights.

The load-bearing detail here is the **validity mask**. Prey die mid-episode, so
the number of agents producing transitions varies from step to step. Storage
stays rectangular -- ``(T, n_team, ...)`` preallocated on the GPU -- and a
boolean ``valid`` mask records which slots hold a real transition. Every
statistic and every loss term reduces over the valid entries only. A dead
agent's slot leaking into a mean would silently bias the gradient by a factor
that depends on how many agents happened to be alive, which is the kind of bug
that produces a plausible-looking curve for the wrong reason;
``tests/test_mappo.py::test_dead_slots_cannot_reach_any_loss_term`` pins it.

Two ``done`` channels exist and they are not the same thing:

* ``agent_dones[t, i]`` -- agent ``i`` was captured on step ``t``. Its return
  chain ends there even though the episode continues for everyone else.
* ``episode_dones[t]`` -- the episode ended for the whole arena on step ``t``.

GAE stops bootstrapping across either boundary. Episodes are collected whole,
so the buffer always ends on an ``episode_dones`` boundary and the terminal
bootstrap value is zero. The horizon is observable to the critic -- the global
state carries ``step / max_steps`` -- so a fixed finite-horizon return is
well defined and truncation needs no special value bootstrap.
"""

from __future__ import annotations

import torch
from torch import Tensor


class TeamRolloutBuffer:
    """Preallocated GPU rollout storage for one team, with GAE."""

    def __init__(
        self,
        capacity: int,
        n_team: int,
        obs_dim: int,
        state_dim: int,
        action_dim: int,
        device: torch.device,
    ) -> None:
        """Allocate every tensor up front.

        Args:
            capacity: Number of decision steps stored per iteration.
            n_team: Roster size of this team; slot count, not live count.
            obs_dim: Local observation width.
            state_dim: Centralized state width.
            action_dim: Continuous action channels.
            device: Device every tensor lives on, CUDA in practice.
        """
        self.capacity = capacity
        self.n_team = n_team
        self.device = device

        self.observations = torch.zeros(
            (capacity, n_team, obs_dim), dtype=torch.float32, device=device
        )
        self.states = torch.zeros(
            (capacity, state_dim), dtype=torch.float32, device=device
        )
        self.actions = torch.zeros(
            (capacity, n_team, action_dim), dtype=torch.float32, device=device
        )
        self.log_probs = torch.zeros(
            (capacity, n_team), dtype=torch.float32, device=device
        )
        self.rewards = torch.zeros(
            (capacity, n_team), dtype=torch.float32, device=device
        )
        self.values = torch.zeros(
            (capacity, n_team), dtype=torch.float32, device=device
        )
        self.advantages = torch.zeros(
            (capacity, n_team), dtype=torch.float32, device=device
        )
        self.returns = torch.zeros(
            (capacity, n_team), dtype=torch.float32, device=device
        )
        self.valid = torch.zeros((capacity, n_team), dtype=torch.bool, device=device)
        self.agent_dones = torch.zeros(
            (capacity, n_team), dtype=torch.bool, device=device
        )
        self.episode_dones = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.position = 0

    def reset(self) -> None:
        """Rewind the write cursor and clear the masks.

        Only the masks need clearing: every other tensor is fully overwritten
        for a slot the moment that slot is marked valid, and an invalid slot's
        payload is never read.
        """
        self.position = 0
        self.valid.zero_()
        self.agent_dones.zero_()
        self.episode_dones.zero_()
        self.rewards.zero_()

    @property
    def full(self) -> bool:
        """Whether the buffer has taken its configured number of steps."""
        return self.position >= self.capacity

    def add(
        self,
        observations: Tensor,
        state: Tensor,
        actions: Tensor,
        log_probs: Tensor,
        rewards: Tensor,
        value: Tensor,
        valid: Tensor,
        agent_dones: Tensor,
        episode_done: bool,
    ) -> None:
        """Store one decision step.

        Args:
            observations: ``(n_team, obs_dim)``; invalid rows are ignored.
            state: ``(state_dim,)`` centralized state seen at this step.
            actions: ``(n_team, action_dim)`` actions taken.
            log_probs: ``(n_team,)`` log-probabilities under the acting policy.
            rewards: ``(n_team,)`` rewards received for this step.
            value: Scalar centralized value of ``state``, broadcast across the
                team's slots. One state, one team critic, one value.
            valid: ``(n_team,)`` mask of slots that really acted this step.
            agent_dones: ``(n_team,)`` per-agent terminations on this step.
            episode_done: Whether the arena episode ended on this step.
        """
        if self.full:
            raise RuntimeError("rollout buffer is full; call reset() first")
        index = self.position
        self.observations[index] = observations
        self.states[index] = state
        self.actions[index] = actions
        self.log_probs[index] = log_probs
        self.rewards[index] = rewards
        self.values[index] = value
        self.valid[index] = valid
        self.agent_dones[index] = agent_dones
        self.episode_dones[index] = episode_done
        self.position += 1

    def compute_gae(self, gamma: float, gae_lambda: float) -> None:
        """Fill ``advantages`` and ``returns`` by backward GAE recursion.

        The bootstrap beyond the final stored step is zero, which is exact
        because the buffer always ends on an episode boundary.

        ``nonterminal`` closes the chain at *either* boundary -- the agent's own
        death or the end of the episode -- so an agent captured mid-episode does
        not inherit the returns of the steps its team-mates went on to collect.
        Slots after an agent's death carry no valid transition, so whatever the
        recursion computes for them is overwritten with zero at the end; the
        important part is that ``nonterminal`` is clear on the death step, which
        stops that garbage propagating backwards into the agent's real
        transitions.
        """
        steps = self.position
        if steps == 0:
            return
        nonterminal = (
            ~(self.agent_dones[:steps] | self.episode_dones[:steps, None])
        ).float()
        values = self.values[:steps]
        rewards = self.rewards[:steps]

        advantages = torch.zeros_like(values)
        running = torch.zeros(self.n_team, dtype=torch.float32, device=self.device)
        for index in range(steps - 1, -1, -1):
            next_value = values[index + 1] if index + 1 < steps else 0.0
            delta = rewards[index] + gamma * next_value * nonterminal[index]
            delta = delta - values[index]
            running = delta + gamma * gae_lambda * nonterminal[index] * running
            advantages[index] = running

        valid = self.valid[:steps]
        self.advantages[:steps] = torch.where(valid, advantages, 0.0)
        self.returns[:steps] = torch.where(valid, advantages + values, 0.0)

    def flatten_valid(self) -> dict[str, Tensor]:
        """Return every valid transition, flattened to a batch dimension.

        The centralized state is shared by the whole team at a step, so it is
        expanded to one row per agent before selection. That is what makes a
        minibatch of agent-transitions well formed: each row is a matched
        ``(local observation, global state, action)`` triple.
        """
        steps = self.position
        valid = self.valid[:steps]
        rows = valid.reshape(-1).nonzero(as_tuple=True)[0]
        states = self.states[:steps, None, :].expand(steps, self.n_team, -1)
        return {
            "observations": self.observations[:steps].reshape(
                -1, self.observations.shape[-1]
            )[rows],
            "states": states.reshape(-1, states.shape[-1])[rows],
            "actions": self.actions[:steps].reshape(-1, self.actions.shape[-1])[rows],
            "log_probs": self.log_probs[:steps].reshape(-1)[rows],
            "advantages": self.advantages[:steps].reshape(-1)[rows],
            "returns": self.returns[:steps].reshape(-1)[rows],
            "values": self.values[:steps].reshape(-1)[rows],
        }

    def close_episode(self, start: int) -> None:
        """Mark this team's last stored step of an episode as a boundary.

        ``add``'s ``episode_done`` records when the *arena* episode ended, which
        is not always this team's last stored step. If every Prey is captured on
        step 51 of a 200 step episode, the Prey buffer's final entry for that
        episode is step 51 while the arena runs on to step 199 with Predators
        only. Without an explicit close, the backward recursion would treat the
        first step of the *next* episode as the temporal successor of step 51
        for any slot that did not itself terminate there.

        Args:
            start: The write cursor recorded before the episode began. Nothing
                is marked if the team stored no transitions at all.
        """
        if self.position > start:
            self.episode_dones[self.position - 1] = True
