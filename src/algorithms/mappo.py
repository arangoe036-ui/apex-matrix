"""MAPPO trainer for the Apex Matrix arena.

Centralized training with decentralized execution. Each team owns one
:class:`~src.agents.actor_critic.ActorCritic`: a single actor shared by every
agent on the team (parameter sharing across a homogeneous population, which is
what makes MAPPO sample-efficient) and its own centralized critic over the
shared global state. The state is shared between the teams; the value function
is not, because Predator and Prey returns are opposed and one network cannot
represent both.

Run it with::

    python -m src.algorithms.mappo --config configs/default.yaml

What this module deliberately does not do is treat a rising self-play reward
curve as evidence of learning. Predators and Prey train against each other, so
each side is part of the other's environment and the reward signal is
non-stationary: both sides can improve substantially while mean reward stays
flat, and a rising curve is equally consistent with one side improving and the
other side getting worse. The defensible experiment freezes one side --
``train_predators``/``train_prey`` in the config -- which makes the task
stationary and improvement unambiguous.

Two credit-assignment notes, because both are choices rather than defaults:

* Advantages are computed **per agent** from that agent's own rewards, with the
  team's centralized ``V(s_t)`` as the baseline. A state-dependent baseline
  leaves the policy gradient unbiased whether or not it is the exact value
  function, so this keeps per-agent credit -- the Predator that actually landed
  the capture receives the ``+10`` -- instead of smearing it across the team.
  The critic's regression target is the per-agent return, so it learns the mean
  per-agent value of a state, which is what it is being asked for.
* Dead agents' slots are masked out of every statistic and every loss term. See
  :mod:`src.algorithms.buffer`.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from torch import Tensor, nn

from src.agents.actor_critic import ACTION_DIM, OBS_DIM, ActorCritic, default_device
from src.algorithms.buffer import TeamRolloutBuffer
from src.envs.core_env import ApexMatrixEnv, CarcassConfig, MetabolismConfig
from src.envs.observation import (
    PREDATOR,
    PREY,
    IdentityConfig,
    ReproductionConfig,
    TraitConfig,
    global_state_dim,
)

TEAMS = (PREDATOR, PREY)
CHECKPOINT_NAME = "checkpoint.pt"
# Bumped whenever the checkpoint payload layout changes. The loader refuses
# any other value rather than guessing at an older shape.
CHECKPOINT_FORMAT = 1
# Episode seeds are drawn from disjoint bands so a training rollout can never
# land on a layout the held-out evaluation set uses.
TRAIN_SEED_BAND = 100_000
EVAL_SEED_BAND = 900_000
METRIC_COLUMNS = (
    "iteration",
    "env_steps",
    "episodes",
    "wall_time_s",
    "episode_length",
    "captures_per_episode",
    "grazes_per_episode",
    "evasions_per_episode",
    # Milestone 3b. A strike now wounds rather than kills, so "landed" and "killed"
    # are different counts and the gap between them is the wounds inflicted. Kills
    # alone can no longer be read as strike accuracy.
    "strikes_landed_per_episode",
    # Deaths split by cause and team. captures_per_episode already counts prey
    # lost to predation, but a starvation count reported beside it is the only
    # way to tell an arena where prey are hunted from one where they simply run
    # out of food.
    "predator_starvations_per_episode",
    "prey_starvations_per_episode",
    "predator_survivors",
    "prey_survivors",
    # Mean energy per SURVIVING agent at truncation, denominator the survivor count
    # rather than the roster: it is the quantity SURVIVAL_ENERGY_COEF prices, and a
    # roster denominator would report a full-bellied lone survivor as starving.
    # nan when a team had no survivors at all, never 0.0, which would read as an
    # empty stomach rather than as an empty team.
    "predator_survivor_energy",
    "prey_survivor_energy",
    # Milestone 9. Births are per team and one per newborn; failed births are the
    # gestations that completed against a full roster, which is what a population
    # pressing its own cap looks like. ``newborn_survivors`` is the generations
    # reading -- how many of the agents alive at the end were born during the episode --
    # and ``live_agent_steps`` is the denominator every rate that used to be a
    # per-episode total now needs, because how many agents existed to contribute to one
    # is no longer a constant.
    "predator_births_per_episode",
    "prey_births_per_episode",
    "failed_births_per_episode",
    "matings_per_episode",
    "mating_attempts_per_episode",
    # The refusal breakdown M9.6 asked for by name. Four causes that partition the
    # attempts with ``matings``, plus ``ready_without_partner``, which is counted over a
    # different denominator on purpose: a female who satisfies every predicate she
    # controls and has nobody in range is not an attempt at all.
    "refused_pregnant_per_episode",
    "refused_energy_per_episode",
    "refused_cooldown_per_episode",
    "refused_taken_per_episode",
    "ready_without_partner_per_episode",
    "predator_newborn_survivors",
    "prey_newborn_survivors",
    # Stage C. ``newborn_survivors`` above is generation 1 surviving and cannot say
    # whether the population REPLACED itself; these two can. ``max_generation`` is the
    # deepest lineage any episode of the iteration reached and
    # ``second_generation_births`` counts the births whose parent was itself born during
    # the same episode -- the only event that makes "sustains across generations" true.
    "predator_max_generation",
    "prey_max_generation",
    "predator_second_generation_births_per_episode",
    "prey_second_generation_births_per_episode",
    "predator_live_agent_steps",
    "prey_live_agent_steps",
    "predator_return",
    "prey_return",
    "predator_policy_loss",
    "predator_value_loss",
    "predator_entropy",
    "predator_approx_kl",
    "predator_clip_fraction",
    "prey_policy_loss",
    "prey_value_loss",
    "prey_entropy",
    "prey_approx_kl",
    "prey_clip_fraction",
)


def _from_mapping(cls: type, mapping: dict[str, Any] | None) -> Any:
    """Build a config dataclass from ``mapping``, rejecting unknown keys.

    A silently ignored typo in a hyperparameter name is a result that cannot be
    reproduced, so an unknown key is an error rather than a default.
    """
    mapping = dict(mapping or {})
    known = {entry.name for entry in fields(cls)}
    unknown = sorted(set(mapping) - known)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {unknown}")
    return cls(**mapping)


@dataclass
class EnvConfig:
    """Arena shape and population. Locomotion constants are not configurable."""

    num_predators: int = 4
    num_prey: int = 8
    num_obstacles: int = 6
    num_food: int = 12
    max_cycles: int = 200
    arena_size: float = 80.0


@dataclass
class PPOConfig:
    """PPO hyperparameters. Reward coefficients are not among them."""

    learning_rate: float = 3.0e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    # 10 epochs over 8 minibatches, matching every shipped YAML. Fixed on a
    # KL diagnostic before the graded runs, not on any experiment outcome.
    epochs: int = 10
    minibatches: int = 8
    hidden_dim: int = 256
    log_std_init: float = -0.5


@dataclass
class TrainingConfig:
    """Run length, which teams learn, and where the numbers are written."""

    experiment: str = "default_selfplay"
    seed: int = 0
    iterations: int = 20
    episodes_per_iteration: int = 5
    train_predators: bool = True
    train_prey: bool = True
    baseline_episodes: int = 30
    eval_episodes: int = 30
    runs_root: str = "runs"


@dataclass
class TrainerConfig:
    """Whole-run configuration, one YAML file's worth.

    ``metabolism``, ``traits``, ``carcass`` and ``identity`` are the four
    physics-adjacent sections a config may set. Metabolism because every rate in it has
    to be read against the 20 second episode the arena actually runs -- see
    :class:`~src.envs.core_env.MetabolismConfig`; traits because Milestone 5 asks
    whether coordination appears once acting alone stops working, and that question is
    a pair of per-team speed ceilings and one boolean; carcass because Milestone 7
    asks whether a pack kill should feed the whole pack, and that question is one
    boolean and one fraction of ``capture_energy``; identity because Milestone 8 asks
    whether four Predators sharing one network can hold different roles once they can
    tell themselves apart, and that question is one boolean. A number that can only be
    checked by editing source is a number nobody checks.

    **The carcass block is a sharing rule, not a price.** No reward *coefficient* is
    reachable from a YAML file and none becomes reachable here:
    ``CAPTURE_REWARD`` stays at 10.0 in ``src/envs/rewards.py`` and
    ``undivided_capture_credit`` decides how many contributors are paid it rather
    than what it is worth. ``test_the_trainer_exposes_no_reward_coefficient`` covers
    this block for the same reason it covers ``metabolism``.

    **``configs/default.yaml`` carries no ``traits:``, ``carcass:`` or ``identity:``
    block and must not gain one.** Every arm of every experiment through Milestone 7
    was trained under one shared speed ceiling with no hiding and a damage-weighted
    capture split, which is exactly :class:`TraitConfig`'s and
    :class:`~src.envs.core_env.CarcassConfig`'s defaults, so each absent block is the
    reference arm's own configuration rather than an omission.

    ``identity`` is the exception to that reading and it is stated here because it
    matters: an absent block loads as ``IdentityConfig()``, which is **visible**, so
    the committed default is a 144-wide arena and no earlier run's weights fit it. That
    is deliberate -- the observation width is not a config field, so there is no setting
    of this block that describes the 136-wide arena those runs trained in, and
    ``resolve_identity_config`` refuses an absent block rather than inventing one.
    """

    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    metabolism: MetabolismConfig = field(default_factory=MetabolismConfig)
    traits: TraitConfig = field(default_factory=TraitConfig)
    carcass: CarcassConfig = field(default_factory=CarcassConfig)
    identity: IdentityConfig = field(default_factory=IdentityConfig)
    reproduction: ReproductionConfig = field(default_factory=ReproductionConfig)

    @classmethod
    def load(cls, path: str | Path) -> TrainerConfig:
        """Read a YAML config, rejecting unknown top-level or nested keys.

        The section names are derived from this class's own fields rather than
        transcribed, so a block added above cannot be silently ignored by the loader
        that is supposed to read it.
        """
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        sections = {entry.name for entry in fields(cls)}
        unknown = sorted(set(raw) - sections)
        if unknown:
            raise ValueError(f"unknown config sections: {unknown}")
        return cls(
            env=_from_mapping(EnvConfig, raw.get("env")),
            ppo=_from_mapping(PPOConfig, raw.get("ppo")),
            training=_from_mapping(TrainingConfig, raw.get("training")),
            metabolism=_from_mapping(MetabolismConfig, raw.get("metabolism")),
            traits=_from_mapping(TraitConfig, raw.get("traits")),
            carcass=_from_mapping(CarcassConfig, raw.get("carcass")),
            identity=_from_mapping(IdentityConfig, raw.get("identity")),
            reproduction=_from_mapping(ReproductionConfig, raw.get("reproduction")),
        )


class TeamRunner:
    """One team's policy, optimizer, rollout storage and slot bookkeeping.

    ``slot_of`` maps an agent id to its fixed row in the team's rectangular
    buffer. The mapping never changes during an episode, which is what lets a
    dead agent simply stop marking its row valid instead of shifting everyone
    else's data.
    """

    def __init__(
        self,
        team: str,
        agent_ids: list[str],
        config: TrainerConfig,
        state_dim: int,
        device: torch.device,
        trainable: bool,
    ) -> None:
        """Build the policy, its optimizer and its rollout buffer.

        Args:
            team: ``PREDATOR`` or ``PREY``.
            agent_ids: This team's roster, in environment order.
            config: Whole-run configuration.
            state_dim: Centralized state width.
            device: Device the policy and buffer live on.
            trainable: When ``False`` the policy is frozen: it still acts, and
                its transitions are still stored, but no update ever touches
                its parameters. This is the "freeze one side" lever that makes
                the learning experiment stationary.
        """
        self.team = team
        self.agent_ids = agent_ids
        self.trainable = trainable
        self.slot_of = {agent_id: slot for slot, agent_id in enumerate(agent_ids)}
        self.n_team = len(agent_ids)
        self.device = device
        self.ppo = config.ppo

        self.policy = ActorCritic(
            obs_dim=OBS_DIM,
            state_dim=state_dim,
            action_dim=ACTION_DIM,
            hidden_dim=config.ppo.hidden_dim,
            log_std_init=config.ppo.log_std_init,
            device=device,
        )
        if not trainable:
            for parameter in self.policy.parameters():
                parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=config.ppo.learning_rate, eps=1e-5
        )
        # One spare step per episode of headroom. ``add`` raises when the
        # buffer is full, so an exact fit turns any future off-by-one in the
        # horizon into an aborted run; the slack costs about 20 KB per team.
        capacity = config.training.episodes_per_iteration * (config.env.max_cycles + 1)
        self.buffer = TeamRolloutBuffer(
            capacity=capacity,
            n_team=self.n_team,
            obs_dim=OBS_DIM,
            state_dim=state_dim,
            action_dim=ACTION_DIM,
            device=device,
        )

    def parameter_snapshot(self) -> dict[str, Tensor]:
        """Return a detached clone of every parameter, for equality checks."""
        return {
            name: parameter.detach().clone()
            for name, parameter in self.policy.named_parameters()
        }

    def update(self) -> dict[str, float]:
        """Run the clipped PPO update over this team's valid transitions.

        Returns:
            Policy loss, value loss, entropy, approximate KL and clip fraction,
            each averaged over every minibatch of every epoch. An empty dict
            when the team is frozen or produced no valid transitions.
        """
        if not self.trainable:
            return {}
        self.buffer.compute_gae(self.ppo.gamma, self.ppo.gae_lambda)
        batch = self.buffer.flatten_valid()
        count = int(batch["advantages"].numel())
        if count < 2:
            return {}

        advantages = batch["advantages"]
        # Normalized across the valid entries only: ``flatten_valid`` has
        # already dropped every masked slot, so no dead agent reaches the mean
        # or the standard deviation.
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        totals = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
        }
        batches = 0
        # ``tensor_split`` gives exactly ``minibatches`` groups and absorbs the
        # remainder into them. Striding by ``count // minibatches`` does not:
        # at ``count = 7357`` with 8 minibatches it walks a 919-row stride nine
        # times and orphans a tenth group of 5 rows, so 0.07% of the data would
        # carry 11.1% of every metric this method averages -- and every gradient
        # step taken on those 5 rows is an Adam step on a 5-sample estimate.
        # That only bites a team whose valid-transition count is ragged because
        # members died mid-episode, which is exactly the Prey experiment.
        sections = min(self.ppo.minibatches, count)
        for _ in range(self.ppo.epochs):
            order = torch.randperm(count, device=self.device)
            for rows in torch.tensor_split(order, sections):
                metrics = self._minibatch_step(batch, advantages, rows)
                for key, value in metrics.items():
                    totals[key] += value
                batches += 1
        return {key: value / max(batches, 1) for key, value in totals.items()}

    def _minibatch_step(
        self, batch: dict[str, Tensor], advantages: Tensor, rows: Tensor
    ) -> dict[str, float]:
        """Take one clipped-surrogate gradient step on one minibatch."""
        clip = self.ppo.clip_range
        log_probs, entropy, values = self.policy.evaluate_actions(
            batch["observations"][rows], batch["states"][rows], batch["actions"][rows]
        )
        log_ratio = log_probs - batch["log_probs"][rows]
        ratio = log_ratio.exp()
        mini_advantages = advantages[rows]
        policy_loss = -torch.min(
            ratio * mini_advantages,
            ratio.clamp(1.0 - clip, 1.0 + clip) * mini_advantages,
        ).mean()

        returns = batch["returns"][rows]
        old_values = batch["values"][rows]
        value_clip = self.ppo.value_clip_range
        clipped = old_values + (values - old_values).clamp(-value_clip, value_clip)
        value_loss = 0.5 * torch.max((values - returns) ** 2, (clipped - returns) ** 2)
        value_loss = value_loss.mean()
        entropy_mean = entropy.mean()

        loss = (
            policy_loss
            + self.ppo.value_coef * value_loss
            - self.ppo.entropy_coef * entropy_mean
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.ppo.max_grad_norm)
        self.optimizer.step()

        with torch.no_grad():
            # k3 estimator: lower variance and never negative, unlike the naive
            # mean of ``-log_ratio``.
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction = ((ratio - 1.0).abs() > clip).float().mean()
        return {
            "policy_loss": float(policy_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "entropy": float(entropy_mean.detach()),
            "approx_kl": float(approx_kl),
            "clip_fraction": float(clip_fraction),
        }


@dataclass
class EpisodeStats:
    """What one episode produced, in the units the metrics CSV reports.

    ``captures`` is prey lost to predation and ``starvations`` is deaths by
    hunger, per team. They are separate fields all the way to the CSV because an
    arena where prey are hunted and one where prey run out of food produce the
    same total death count and nothing else in common.
    """

    seed: int = 0
    length: int = 0
    captures: int = 0
    grazes: int = 0
    evasions: int = 0
    # Predator-steps on which damage landed. Larger than ``captures`` by the number
    # of wounds that never converted, which is a distinction the old one-hit kill
    # did not have.
    strikes_landed: int = 0
    returns: dict[str, float] = field(default_factory=dict)
    starvations: dict[str, int] = field(default_factory=dict)
    survivors: dict[str, int] = field(default_factory=dict)
    # --- Milestone 9 -------------------------------------------------------
    # Newborns this team gained, one per birth: ``RewardEvents.births`` lands on the
    # mother only, so summing it over a team counts the agents that JOINED it and never
    # double-counts the two parents.
    #
    # Zero-filled per team by default, unlike the four fields above it. Those are always
    # written by :meth:`MAPPOTrainer._run_episode`; these three are also read by
    # :func:`_aggregate` from stub episodes the tests build, and an ``EpisodeStats``
    # missing a team is not a half-described episode -- it is one whose team is
    # unrepresented, which is a KeyError waiting for the first caller that did not think
    # about it.
    births: dict[str, int] = field(default_factory=lambda: {team: 0 for team in TEAMS})
    # Agents alive at truncation that were born during the episode -- the "generations"
    # reading M9.5 asks for, and the one number that says whether reproduction produced
    # anything that lasted rather than anything at all.
    newborn_survivors: dict[str, int] = field(
        default_factory=lambda: {team: 0 for team in TEAMS}
    )
    # --- Stage C ------------------------------------------------------------
    # Births keyed by the CHILD's generation, per team, straight off
    # ``ReproductionCounters``; and the deepest generation any row of that team
    # reached, born or spawned.
    #
    # ``newborn_survivors`` above cannot express what Stage C's Q1 asks. It is
    # generation 1 surviving -- some babies lived -- and reads identically whether the
    # population replaced itself or not. A **generation-2 birth** is the difference:
    # an agent born during this episode became a parent during the same episode. That,
    # and nothing weaker, is what "sustains across generations" means, so it is counted
    # rather than inferred from a survivor count.
    births_by_generation: dict[str, dict[int, int]] = field(
        default_factory=lambda: {team: {} for team in TEAMS}
    )
    max_generation: dict[str, int] = field(
        default_factory=lambda: {team: 0 for team in TEAMS}
    )
    # Live agent-STEPS per team: the sum over steps of how many of this team's agents
    # were alive to contribute. It is the denominator M9.6 requires wherever a
    # per-episode total would now mislead, and with a population that changes within an
    # episode that is nearly everywhere. Carried as a count rather than as a rate so the
    # division is done once, over the right denominator, across episodes.
    live_agent_steps: dict[str, int] = field(
        default_factory=lambda: {team: 0 for team in TEAMS}
    )
    # Arena-level reproduction totals, straight off ``ReproductionCounters``: gestations
    # that completed with no dormant roster row to land in, successful matings, and
    # every (female, male-in-range) pair that had the chance. The last two are what
    # separate "the predicate could never fire" from "it fired and produced nothing".
    failed_births: int = 0
    matings: int = 0
    mating_attempts: int = 0
    # The refusal breakdown, by name, because M9.6 required it by name and because it is
    # the one instrument that can test WHY a birth rate moved rather than that it did.
    # It was accumulated in the arena from the start and then thrown away here: none of
    # these five reached ``summary.json``, so every mechanism question the milestone
    # raised had to be answered by an out-of-band measurement instead of by the run's
    # own artifact. Every attempt lands in exactly one of ``matings`` and the four
    # ``refused_*`` fields; ``ready_without_partner`` is counted over a different
    # denominator and is deliberately outside that sum -- see
    # :class:`~src.envs.core_env.ReproductionCounters`.
    refused_pregnant: int = 0
    refused_energy: int = 0
    refused_cooldown: int = 0
    refused_taken: int = 0
    ready_without_partner: int = 0
    # Energy held at truncation, summed over this team's survivors. Kept as a sum
    # beside the survivor count so the mean can be taken over the right
    # denominator once, across episodes, instead of averaging per-episode means
    # whose denominators differ.
    survivor_energy: dict[str, float] = field(default_factory=dict)


class MAPPOTrainer:
    """Collect rollouts from the arena and improve each trainable team."""

    def __init__(
        self, config: TrainerConfig, device: torch.device | None = None
    ) -> None:
        """Build the environment, both team runners and the run directory.

        Args:
            config: Whole-run configuration.
            device: Override for the compute device; CUDA by default.
        """
        self.config = config
        self.device = device or default_device()
        torch.manual_seed(config.training.seed)
        np.random.seed(config.training.seed)
        self._rng = np.random.default_rng(config.training.seed)

        self.env = ApexMatrixEnv(
            num_predators=config.env.num_predators,
            num_prey=config.env.num_prey,
            num_obstacles=config.env.num_obstacles,
            num_food=config.env.num_food,
            max_cycles=config.env.max_cycles,
            arena_size=config.env.arena_size,
            metabolism=config.metabolism,
            traits=config.traits,
            carcass=config.carcass,
            identity=config.identity,
            reproduction=config.reproduction,
        )
        self.state_dim = global_state_dim(len(self.env.possible_agents))
        trainable = {
            PREDATOR: config.training.train_predators,
            PREY: config.training.train_prey,
        }
        self.runners: dict[str, TeamRunner] = {
            team: TeamRunner(
                team=team,
                agent_ids=[
                    agent_id
                    for agent_id in self.env.possible_agents
                    if agent_id.startswith(team)
                ],
                config=config,
                state_dim=self.state_dim,
                device=self.device,
                trainable=trainable[team],
            )
            for team in TEAMS
        }
        self._scratch = {
            team: {
                "observations": np.zeros((runner.n_team, OBS_DIM), dtype=np.float32),
                "rewards": np.zeros(runner.n_team, dtype=np.float32),
                "valid": np.zeros(runner.n_team, dtype=bool),
                "dones": np.zeros(runner.n_team, dtype=bool),
            }
            for team, runner in self.runners.items()
        }
        self.run_dir = Path(config.training.runs_root) / config.training.experiment
        self.run_dir = self.run_dir / f"seed{config.training.seed}"
        self.env_steps = 0
        self._train_episodes = 0

    # --- Rollout ------------------------------------------------------------

    def _run_episode(
        self, seed: int, store: bool, random_actions: bool = False
    ) -> EpisodeStats:
        """Play one episode to its end.

        Args:
            seed: Arena layout seed.
            store: Append every transition to the teams' rollout buffers.
            random_actions: Ignore the policies and act uniformly at random.
                This is how the random-action baseline is measured rather than
                assumed.

        Returns:
            Per-episode statistics, with team returns normalized by roster size
            so they are comparable across teams and across episodes in which
            different numbers of agents died.
        """
        observations, _ = self.env.reset(seed=seed)
        stats = EpisodeStats(
            seed=seed,
            returns={team: 0.0 for team in TEAMS},
            starvations={team: 0 for team in TEAMS},
            survivors={team: 0 for team in TEAMS},
            survivor_energy={team: 0.0 for team in TEAMS},
            births={team: 0 for team in TEAMS},
            newborn_survivors={team: 0 for team in TEAMS},
            live_agent_steps={team: 0 for team in TEAMS},
        )
        while self.env.agents:
            state = self.env.state()
            state_tensor = torch.as_tensor(state, device=self.device)
            pending: dict[str, dict[str, Any]] = {}
            actions: dict[str, NDArray[np.float32]] = {}

            for team, runner in self.runners.items():
                scratch = self._scratch[team]
                live = [
                    agent_id
                    for agent_id in self.env.agents
                    if agent_id in runner.slot_of
                ]
                scratch["observations"].fill(0.0)
                scratch["valid"].fill(False)
                for agent_id in live:
                    slot = runner.slot_of[agent_id]
                    scratch["observations"][slot] = observations[agent_id]
                    scratch["valid"][slot] = True
                if not live:
                    pending[team] = {"live": live}
                    continue

                observation_tensor = torch.as_tensor(
                    scratch["observations"], device=self.device
                )
                # ``act`` returns the raw Gaussian draw with the log-prob of
                # that same draw, so the pair stored below yields an importance
                # ratio of exactly 1 on the first epoch. The arena clips the
                # action itself (``ApexMatrixEnv._marshal_actions``), so the
                # unbounded value handed over here is bounded before any physics
                # touches it. See ``ActorCritic.act`` for why the pair must
                # not be clamped apart.
                team_actions, log_probs = runner.policy.act(observation_tensor)
                value = runner.policy.value(state_tensor.unsqueeze(0)).squeeze(0)
                numpy_actions = team_actions.cpu().numpy()
                for agent_id in live:
                    slot = runner.slot_of[agent_id]
                    actions[agent_id] = (
                        self._rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
                        if random_actions
                        else numpy_actions[slot]
                    )
                pending[team] = {
                    "live": live,
                    "observations": observation_tensor,
                    "actions": team_actions,
                    "log_probs": log_probs,
                    "value": value,
                }

            observations, rewards, terminations, _, infos = self.env.step(actions)
            self.env_steps += 1
            stats.length += 1
            stats.captures += sum(info["captures"] for info in infos.values())
            stats.grazes += sum(1 for info in infos.values() if info["grazed"])
            stats.evasions += sum(1 for info in infos.values() if info["evaded_strike"])
            stats.strikes_landed += sum(
                1 for info in infos.values() if info["damage_dealt"] > 0.0
            )
            episode_done = not self.env.agents

            for team, runner in self.runners.items():
                scratch = self._scratch[team]
                live = pending[team]["live"]
                scratch["rewards"].fill(0.0)
                scratch["dones"].fill(False)
                for agent_id in live:
                    slot = runner.slot_of[agent_id]
                    scratch["rewards"][slot] = rewards[agent_id]
                    scratch["dones"][slot] = terminations[agent_id]
                stats.returns[team] += float(scratch["rewards"].sum()) / runner.n_team
                stats.starvations[team] += sum(
                    1
                    for agent_id, info in infos.items()
                    if info["starved"] and agent_id in runner.slot_of
                )
                stats.births[team] += sum(
                    info["births"]
                    for agent_id, info in infos.items()
                    if agent_id in runner.slot_of
                )
                # The agents that ACTED this step, which is the denominator a per live
                # agent-step rate needs: an agent born on this step did not act on it
                # and must not be counted as having had the chance to.
                stats.live_agent_steps[team] += len(live)
                if not store or not live:
                    continue
                runner.buffer.add(
                    observations=pending[team]["observations"],
                    state=state_tensor,
                    actions=pending[team]["actions"],
                    log_probs=pending[team]["log_probs"],
                    rewards=torch.as_tensor(scratch["rewards"], device=self.device),
                    value=pending[team]["value"],
                    valid=torch.as_tensor(scratch["valid"], device=self.device),
                    agent_dones=torch.as_tensor(scratch["dones"], device=self.device),
                    episode_done=episode_done,
                )
        world = self.env.world
        counters = self.env.reproduction_counters
        stats.failed_births = counters.failed_births
        stats.matings = counters.matings
        stats.mating_attempts = counters.attempts
        stats.refused_pregnant = counters.refused_pregnant
        stats.refused_energy = counters.refused_energy
        stats.refused_cooldown = counters.refused_cooldown
        stats.refused_taken = counters.refused_taken
        stats.ready_without_partner = counters.ready_without_partner
        for team in TEAMS:
            rows = world.team_rows(team, alive_only=False)
            survivors = rows[world.alive[rows]]
            stats.survivors[team] = int(survivors.size)
            stats.survivor_energy[team] = float(world.energy[survivors].sum())
            # Born during this episode and still alive at the end of it. ``spawned`` is
            # the alive mask at reset, so ``~spawned`` is exactly the rows a birth
            # activated -- a dormant row that was never born into is not alive either.
            stats.newborn_survivors[team] = int(
                np.count_nonzero(world.alive[rows] & ~world.spawned[rows])
            )
            # Read off the roster rather than accumulated, and over ALL rows rather than
            # the living ones: a lineage that reached generation 2 and then starved
            # still reached it. A dormant row that was never born into holds 0, which is
            # the minimum, so it cannot raise this.
            stats.max_generation[team] = int(world.generation[rows].max())
            stats.births_by_generation[team] = dict(
                counters.births_by_generation.get(team, {})
            )
        return stats

    def _collect(self) -> dict[str, float]:
        """Fill every buffer with whole episodes and return rollout statistics.

        Episodes are collected whole rather than as a fixed step slice. The
        arena has a hard 200 step horizon that the critic can see -- the global
        state carries ``step / max_steps`` -- so ending the buffer on an episode
        boundary makes the terminal bootstrap exactly zero instead of an
        approximation, and removes partial-episode bookkeeping entirely.
        """
        for runner in self.runners.values():
            runner.buffer.reset()
        episodes = self.config.training.episodes_per_iteration
        collected: list[EpisodeStats] = []
        for _ in range(episodes):
            starts = {
                team: runner.buffer.position for team, runner in self.runners.items()
            }
            seed = TRAIN_SEED_BAND * (self.config.training.seed + 1)
            seed += self._train_episodes
            collected.append(self._run_episode(seed, store=True))
            for team, runner in self.runners.items():
                runner.buffer.close_episode(starts[team])
            self._train_episodes += 1
        return _aggregate(collected)

    def _evaluate_episodes(
        self, episodes: int, random_actions: bool = False
    ) -> list[EpisodeStats]:
        """Score the current policies on a held-out set of arena layouts.

        The layout seeds come from :data:`EVAL_SEED_BAND` and are identical for
        every experiment, seed and checkpoint, so a before/after comparison is
        paired: the same arenas, only the policy differs.

        Returns the individual episodes rather than their mean, because the
        paired statistic is a property of the per-layout *differences* and a
        marginal SEM cannot be turned back into it. They are written to
        ``eval.csv``; see :meth:`_write_eval_csv`.
        """
        return [
            self._run_episode(
                EVAL_SEED_BAND + index, store=False, random_actions=random_actions
            )
            for index in range(episodes)
        ]

    # --- Training -----------------------------------------------------------

    def train(self) -> dict[str, Any]:
        """Run the configured number of iterations and write every number out.

        Returns:
            The run summary that is also written to ``summary.json``: the
            measured baselines, the paired final evaluation, the first and last
            iteration windows, peak VRAM, the path of the saved checkpoint,
            and wall time and environment steps split by phase. The split
            matters because evaluation steps take no PPO update, so a throughput
            figure over all steps flatters the trainer -- 47% of a default run's
            steps are evaluation.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()

        training = self.config.training
        phases = {
            "baseline_uniform_random": self._evaluate_episodes(
                training.baseline_episodes, random_actions=True
            ),
            "baseline_untrained_policy": self._evaluate_episodes(
                training.baseline_episodes
            ),
        }

        train_started = time.perf_counter()
        steps_before_training = self.env_steps
        rows: list[dict[str, Any]] = []
        for iteration in range(1, training.iterations + 1):
            rollout = self._collect()
            row: dict[str, Any] = {
                "iteration": iteration,
                "env_steps": self.env_steps,
                "episodes": self._train_episodes,
                "wall_time_s": round(time.perf_counter() - started, 3),
                "episode_length": rollout["episode_length"],
                "captures_per_episode": rollout["captures"],
                "grazes_per_episode": rollout["grazes"],
                "evasions_per_episode": rollout["evasions"],
                "strikes_landed_per_episode": rollout["strikes_landed"],
                "predator_starvations_per_episode": rollout[f"{PREDATOR}_starvations"],
                "prey_starvations_per_episode": rollout[f"{PREY}_starvations"],
                "predator_survivors": rollout[f"{PREDATOR}_survivors"],
                "prey_survivors": rollout[f"{PREY}_survivors"],
                "predator_survivor_energy": rollout[f"{PREDATOR}_survivor_energy"],
                "prey_survivor_energy": rollout[f"{PREY}_survivor_energy"],
                "predator_births_per_episode": rollout[f"{PREDATOR}_births"],
                "prey_births_per_episode": rollout[f"{PREY}_births"],
                "failed_births_per_episode": rollout["failed_births"],
                "matings_per_episode": rollout["matings"],
                "mating_attempts_per_episode": rollout["mating_attempts"],
                "refused_pregnant_per_episode": rollout["refused_pregnant"],
                "refused_energy_per_episode": rollout["refused_energy"],
                "refused_cooldown_per_episode": rollout["refused_cooldown"],
                "refused_taken_per_episode": rollout["refused_taken"],
                "ready_without_partner_per_episode": rollout["ready_without_partner"],
                "predator_newborn_survivors": rollout[f"{PREDATOR}_newborn_survivors"],
                "prey_newborn_survivors": rollout[f"{PREY}_newborn_survivors"],
                "predator_max_generation": rollout[f"{PREDATOR}_max_generation"],
                "prey_max_generation": rollout[f"{PREY}_max_generation"],
                "predator_second_generation_births_per_episode": rollout[
                    f"{PREDATOR}_second_generation_births"
                ],
                "prey_second_generation_births_per_episode": rollout[
                    f"{PREY}_second_generation_births"
                ],
                "predator_live_agent_steps": rollout[f"{PREDATOR}_live_agent_steps"],
                "prey_live_agent_steps": rollout[f"{PREY}_live_agent_steps"],
                "predator_return": rollout[f"{PREDATOR}_return"],
                "prey_return": rollout[f"{PREY}_return"],
            }
            for team, runner in self.runners.items():
                for key, value in runner.update().items():
                    row[f"{team}_{key}"] = value
            rows.append(row)
            self._write_metrics(rows)
            if iteration % 10 == 0 or iteration == 1:
                print(
                    f"[{training.experiment} seed{training.seed}] "
                    f"iter {iteration:4d}/{training.iterations} "
                    f"steps {self.env_steps:7d} "
                    f"pred {row['predator_return']:8.3f} "
                    f"prey {row['prey_return']:8.3f} "
                    f"caps {row['captures_per_episode']:5.2f} "
                    f"starv {row['predator_starvations_per_episode']:4.1f}/"
                    f"{row['prey_starvations_per_episode']:4.1f} "
                    f"ent {row.get(f'{PREDATOR}_entropy', float('nan')):6.3f}/"
                    f"{row.get(f'{PREY}_entropy', float('nan')):6.3f}",
                    flush=True,
                )

        train_wall_time = time.perf_counter() - train_started
        train_env_steps = self.env_steps - steps_before_training

        phases["final_eval"] = self._evaluate_episodes(training.eval_episodes)
        self._write_eval_csv(phases)
        window = max(1, min(10, training.iterations // 4))
        summary = {
            "experiment": training.experiment,
            "seed": training.seed,
            "device": str(self.device),
            "config": asdict(self.config),
            "env_steps": self.env_steps,
            "train_env_steps": train_env_steps,
            "eval_env_steps": self.env_steps - train_env_steps,
            "wall_time_s": round(time.perf_counter() - started, 2),
            "train_wall_time_s": round(train_wall_time, 2),
            "peak_vram_bytes": (
                int(torch.cuda.max_memory_allocated(self.device))
                if self.device.type == "cuda"
                else 0
            ),
            "baseline_uniform_random": _aggregate(phases["baseline_uniform_random"]),
            "baseline_untrained_policy": _aggregate(
                phases["baseline_untrained_policy"]
            ),
            "final_eval": _aggregate(phases["final_eval"]),
            "eval_layout_seeds": [
                episode.seed for episode in phases["baseline_untrained_policy"]
            ],
            "window_iterations": window,
            "first_window": _window_mean(rows, 0, window),
            "last_window": _window_mean(rows, -window, None),
        }
        summary["checkpoint"] = str(self.save_checkpoint())
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    def save_checkpoint(self, path: Path | None = None) -> Path:
        """Persist both teams' weights next to the run's other artifacts.

        Milestone 2 wrote ``metrics.csv``, ``eval.csv`` and ``summary.json`` and
        nothing else, so every policy it trained was destroyed when the process
        exited and none of its reported behaviour could be replayed or watched.
        This method is the fix.

        The payload carries the whole :class:`TrainerConfig` alongside the
        weights, so a consumer can rebuild the arena the policy actually trained
        in instead of guessing at one. Optimizer state is deliberately absent:
        nothing in this project resumes a run, and storing it would double the
        file for a capability no caller has.

        Args:
            path: Destination file; ``checkpoint.pt`` in the run directory when
                omitted.

        Returns:
            The path written.
        """
        path = path or (self.run_dir / CHECKPOINT_NAME)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": CHECKPOINT_FORMAT,
            "experiment": self.config.training.experiment,
            "seed": self.config.training.seed,
            "env_steps": self.env_steps,
            "state_dim": self.state_dim,
            "config": asdict(self.config),
            "teams": {
                team: {
                    "policy": {
                        name: tensor.detach().to("cpu")
                        for name, tensor in runner.policy.state_dict().items()
                    },
                    "trainable": runner.trainable,
                    "agent_ids": list(runner.agent_ids),
                }
                for team, runner in self.runners.items()
            },
        }
        torch.save(payload, path)
        return path

    def _write_eval_csv(self, phases: dict[str, list[EpisodeStats]]) -> None:
        """Write one row per evaluation episode, keyed by phase and layout seed.

        ``summary.json`` carries only each phase's *marginal* mean and SEM, and
        the comparison this milestone rests on is paired: the statistic of
        interest is the spread of the per-layout differences, which no pair of
        marginal SEMs can reconstruct. Persisting the episodes makes the paired
        SEM regenerable from ``runs/`` instead of existing only in a report.
        """
        path = self.run_dir / "eval.csv"
        columns = [
            "phase",
            "layout_seed",
            "episode_length",
            "captures",
            "grazes",
            "evasions",
            "strikes_landed",
            "failed_births",
            "matings",
            "mating_attempts",
        ]
        for team in TEAMS:
            columns += [
                f"{team}_return",
                f"{team}_starvations",
                f"{team}_survivors",
                f"{team}_survivor_energy",
                f"{team}_births",
                f"{team}_newborn_survivors",
                # Per episode rather than per phase, which is what makes the eval CSV
                # able to answer "did ANY held-out layout produce a second generation"
                # -- a phase maximum cannot be taken apart again into the episodes that
                # produced it. The full per-depth histogram stays in summary.json, where
                # a variable number of columns costs nothing.
                f"{team}_max_generation",
                f"{team}_second_generation_births",
                f"{team}_live_agent_steps",
            ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for phase, episodes in phases.items():
                for episode in episodes:
                    row = {
                        "phase": phase,
                        "layout_seed": episode.seed,
                        "episode_length": episode.length,
                        "captures": episode.captures,
                        "grazes": episode.grazes,
                        "evasions": episode.evasions,
                        "strikes_landed": episode.strikes_landed,
                        "failed_births": episode.failed_births,
                        "matings": episode.matings,
                        "mating_attempts": episode.mating_attempts,
                    }
                    for team in TEAMS:
                        row[f"{team}_return"] = episode.returns[team]
                        row[f"{team}_starvations"] = episode.starvations[team]
                        row[f"{team}_survivors"] = episode.survivors[team]
                        row[f"{team}_survivor_energy"] = episode.survivor_energy[team]
                        row[f"{team}_births"] = episode.births[team]
                        row[f"{team}_newborn_survivors"] = episode.newborn_survivors[
                            team
                        ]
                        row[f"{team}_max_generation"] = episode.max_generation[team]
                        row[f"{team}_second_generation_births"] = sum(
                            count
                            for level, count in episode.births_by_generation[
                                team
                            ].items()
                            if level >= 2
                        )
                        row[f"{team}_live_agent_steps"] = episode.live_agent_steps[team]
                    writer.writerow(row)

    def _write_metrics(self, rows: list[dict[str, Any]]) -> None:
        """Rewrite ``metrics.csv`` so a killed run still leaves usable data."""
        path = self.run_dir / "metrics.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(METRIC_COLUMNS))
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {column: row.get(column, "") for column in METRIC_COLUMNS}
                )


def _aggregate(episodes: list[EpisodeStats]) -> dict[str, float]:
    """Reduce a list of episodes to means and per-team return spread.

    Every value is a finite float, which every consumer of ``summary.json`` assumes and
    ``test_a_short_run_produces_finite_metrics_and_no_nans`` asserts. The generation
    histogram is therefore reported as one key per depth reached rather than as a list.
    """
    if not episodes:
        return {}
    lengths = np.array([episode.length for episode in episodes], dtype=np.float64)
    summary: dict[str, float] = {
        "episodes": float(len(episodes)),
        "episode_length": float(lengths.mean()),
        "captures": float(np.mean([episode.captures for episode in episodes])),
        "grazes": float(np.mean([episode.grazes for episode in episodes])),
        "evasions": float(np.mean([episode.evasions for episode in episodes])),
        "strikes_landed": float(
            np.mean([episode.strikes_landed for episode in episodes])
        ),
        "failed_births": float(
            np.mean([episode.failed_births for episode in episodes])
        ),
        "matings": float(np.mean([episode.matings for episode in episodes])),
        "mating_attempts": float(
            np.mean([episode.mating_attempts for episode in episodes])
        ),
    }
    # Per episode, like ``mating_attempts`` beside them and for the same reason: they
    # share its denominator, so a share of attempts can be taken from the reported means
    # without needing a second normalizer.
    for cause in (
        "refused_pregnant",
        "refused_energy",
        "refused_cooldown",
        "refused_taken",
        "ready_without_partner",
    ):
        summary[cause] = float(
            np.mean([getattr(episode, cause) for episode in episodes])
        )
    for team in TEAMS:
        returns = np.array(
            [episode.returns[team] for episode in episodes], dtype=np.float64
        )
        summary[f"{team}_return"] = float(returns.mean())
        summary[f"{team}_return_std"] = float(returns.std(ddof=0))
        summary[f"{team}_return_sem"] = float(
            returns.std(ddof=1) / np.sqrt(len(returns)) if len(returns) > 1 else 0.0
        )
        summary[f"{team}_starvations"] = float(
            np.mean([episode.starvations[team] for episode in episodes])
        )
        summary[f"{team}_births"] = float(
            np.mean([episode.births[team] for episode in episodes])
        )
        summary[f"{team}_newborn_survivors"] = float(
            np.mean([episode.newborn_survivors[team] for episode in episodes])
        )
        # The deepest generation ANY episode of this phase reached, not a mean of
        # per-episode depths. A mean would answer a question nobody asked -- the claim
        # under test is that a second generation is reachable at all, and averaging it
        # against the episodes where it was not reached buries the one that did.
        summary[f"{team}_max_generation"] = float(
            max(episode.max_generation[team] for episode in episodes)
        )
        # Births per episode at each depth, one key per generation reached. The key set
        # is a property of the phase rather than of this function -- an ABSENT
        # ``..._generation_3`` says no lineage ever got that deep, which is a different
        # statement from a zero at generation 3, and the same distinction
        # ``report_refusals`` makes about fields that pre-date a run. Every value stays
        # a finite float, which is what ``summary.json``'s consumers all assume.
        depth = int(summary[f"{team}_max_generation"])
        for level in range(1, depth + 1):
            summary[f"{team}_births_generation_{level}"] = float(
                np.mean(
                    [
                        episode.births_by_generation[team].get(level, 0)
                        for episode in episodes
                    ]
                )
            )
        # The headline Q1 scalar, carried beside the list because a fixed key is what a
        # CSV column and a cross-arm table can be built on: births to a parent that was
        # itself born during the episode.
        summary[f"{team}_second_generation_births"] = float(
            np.mean(
                [
                    sum(
                        count
                        for level, count in episode.births_by_generation[team].items()
                        if level >= 2
                    )
                    for episode in episodes
                ]
            )
        )
        # Summed rather than averaged, because it is a denominator: a mean of
        # per-episode counts cannot be used to normalize a total taken over all of them.
        summary[f"{team}_live_agent_steps"] = float(
            np.sum([episode.live_agent_steps[team] for episode in episodes])
        )
        survivors = np.array(
            [episode.survivors[team] for episode in episodes], dtype=np.float64
        )
        summary[f"{team}_survivors"] = float(survivors.mean())
        # Per SURVIVING agent, pooled over episodes: the sum of survivors' energy
        # over the number of survivors, never a mean of per-episode means whose
        # denominators differ. nan with no survivors at all, because "no team left"
        # and "a team on an empty stomach" are different findings.
        banked = float(np.sum([episode.survivor_energy[team] for episode in episodes]))
        summary[f"{team}_survivor_energy"] = (
            banked / float(survivors.sum()) if survivors.sum() else float("nan")
        )
    return summary


def _window_mean(
    rows: list[dict[str, Any]], start: int, stop: int | None
) -> dict[str, float]:
    """Average the numeric columns of an iteration window."""
    window = rows[start:stop] if stop is not None else rows[start:]
    if not window:
        return {}
    keys = [
        column
        for column in METRIC_COLUMNS
        if column not in {"iteration", "env_steps", "episodes", "wall_time_s"}
    ]
    means: dict[str, float] = {}
    for key in keys:
        values = [float(row[key]) for row in window if isinstance(row.get(key), float)]
        if values:
            means[key] = float(np.mean(values))
    return means


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command line parser for the training entry point."""
    parser = argparse.ArgumentParser(description="Train Apex Matrix agents with MAPPO.")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to a YAML config; see configs/default.yaml.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the config seed. Also selects the run subdirectory.",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help=(
            "Override the config experiment name, which selects the run "
            "directory. Use it to keep a re-run out of a graded run's folder."
        ),
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Override the iteration count, for smoke tests.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override the compute device, e.g. cpu. CUDA is used by default.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Load a config, run training, and print the headline comparison."""
    arguments = build_arg_parser().parse_args(argv)
    config = TrainerConfig.load(arguments.config)
    if arguments.experiment is not None:
        config.training.experiment = arguments.experiment
    if arguments.seed is not None:
        config.training.seed = arguments.seed
    if arguments.iterations is not None:
        config.training.iterations = arguments.iterations

    device = torch.device(arguments.device) if arguments.device else None
    trainer = MAPPOTrainer(config, device=device)
    summary = trainer.train()

    print(f"\n=== {config.training.experiment} seed {config.training.seed} ===")
    print(f"device {summary['device']}  env steps {summary['env_steps']}")
    print(f"wall time {summary['wall_time_s']}s")
    print(f"peak VRAM {summary['peak_vram_bytes'] / 1e6:.1f} MB")
    for team in TEAMS:
        trained = "TRAINED" if trainer.runners[team].trainable else "frozen "
        key = f"{team}_return"
        print(
            f"  {team:8s} [{trained}] "
            f"uniform-random {summary['baseline_uniform_random'][key]:8.3f}  "
            f"untrained {summary['baseline_untrained_policy'][key]:8.3f}  "
            f"final {summary['final_eval'][key]:8.3f}"
        )
    print(f"metrics: {trainer.run_dir / 'metrics.csv'}")
    print(f"checkpoint: {summary['checkpoint']}")
    return summary


if __name__ == "__main__":
    main()
