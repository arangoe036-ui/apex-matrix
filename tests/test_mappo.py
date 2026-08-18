"""MAPPO trainer tests: masking, GAE, the frozen/degenerate levers, GPU use.

These are correctness tests, not evidence of learning. A green suite says the
machinery does what it claims mechanically; whether the agents actually learn is
settled by the experiments in ``RESULTS.md``, not here.
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from src.agents.actor_critic import ACTION_DIM, OBS_DIM, default_device
from src.algorithms.buffer import TeamRolloutBuffer
from src.algorithms.mappo import (
    METRIC_COLUMNS,
    TEAMS,
    EpisodeStats,
    MAPPOTrainer,
    TeamRunner,
    TrainerConfig,
    _aggregate,
    _from_mapping,
)
from src.envs.core_env import ACTION_DIM as ENV_ACTION_DIM
from src.envs.core_env import (
    ApexMatrixEnv,
    IdentityConfig,
    MetabolismConfig,
)
from src.envs.observation import PREDATOR, PREY

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
STATE_DIM = 32


def _tiny_config(tmp_path: Path, **training: object) -> TrainerConfig:
    """Return a config small enough to run inside a unit test."""
    config = TrainerConfig.load(CONFIG_DIR / "default.yaml")
    config.env.num_predators = 2
    config.env.num_prey = 3
    config.env.num_obstacles = 2
    config.env.num_food = 4
    config.env.max_cycles = 12
    config.training.iterations = 2
    config.training.episodes_per_iteration = 1
    config.training.baseline_episodes = 1
    config.training.eval_episodes = 1
    config.ppo.minibatches = 2
    config.ppo.epochs = 2
    config.training.runs_root = str(tmp_path)
    for key, value in training.items():
        setattr(config.training, key, value)
    return config


def _buffer(capacity: int = 6, n_team: int = 2) -> TeamRolloutBuffer:
    """Return an empty buffer on the default device."""
    return TeamRolloutBuffer(
        capacity=capacity,
        n_team=n_team,
        obs_dim=OBS_DIM,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        device=default_device(),
    )


# --- Config -----------------------------------------------------------------


def test_every_shipped_config_loads() -> None:
    """Every committed config parses and agrees on the arena it measures.

    Six as of Milestone 9, which adds the two staging arms. The count is asserted rather
    than derived so that a config file appearing without a test knowing about it fails
    here, and the three arena assertions below hold across all of them: the Milestone 9
    arms change the ROSTER -- the live population plus dormant rows -- and deliberately
    not the live population, the arena size or the obstacle and food counts.
    """
    configs = sorted(CONFIG_DIR.glob("*.yaml"))
    assert len(configs) == 6
    loaded = [TrainerConfig.load(path) for path in configs]
    assert {config.env.arena_size for config in loaded} == {80.0}
    assert {config.env.num_predators for config in loaded} == {4}
    assert {config.env.num_prey for config in loaded} == {8}


def test_the_experiment_configs_encode_the_three_experiments() -> None:
    """Each experiment config differs from the others only where it should."""
    one = TrainerConfig.load(CONFIG_DIR / "exp1_predators_vs_frozen_prey.yaml")
    two = TrainerConfig.load(CONFIG_DIR / "exp2_prey_vs_frozen_predators.yaml")
    three = TrainerConfig.load(CONFIG_DIR / "exp3_degenerate_control.yaml")

    assert (one.training.train_predators, one.training.train_prey) == (True, False)
    assert (two.training.train_predators, two.training.train_prey) == (False, True)
    # The control is experiment 1 with the learning signal destroyed and nothing
    # else touched. If this ever diverges the control stops controlling for
    # anything.
    assert three.training.train_predators is True
    assert three.training.train_prey is False
    assert three.ppo.learning_rate == 0.0
    assert one.ppo.learning_rate > 0.0
    assert three.training.iterations == one.training.iterations
    assert three.training.episodes_per_iteration == one.training.episodes_per_iteration
    assert three.env == one.env


def test_an_unknown_config_key_is_an_error_not_a_default() -> None:
    """A mistyped hyperparameter must fail loudly, not be silently ignored."""
    with pytest.raises(ValueError, match="unknown"):
        _from_mapping(type(TrainerConfig().ppo), {"learnign_rate": 1.0})


# --- Reward coefficients are not the trainer's business ---------------------


def test_survivor_energy_is_per_surviving_agent_and_not_per_roster_slot() -> None:
    """The denominator of the one new ratio in this milestone, pinned three ways.

    A per-agent numerator over a team-total denominator has already produced a 4.00x
    error on this project, and ``*_survivor_energy`` is exactly that shape of
    quantity: energy summed over survivors, divided by a count that could plausibly
    be the roster, the episode count, or the survivors. It is the survivors.

    Two episodes: 2 predator survivors holding 60 between them, then 1 holding 90.
    The three candidate answers are all different numbers, so the assertions
    distinguish them rather than merely accepting one:

    * survivors pooled  -> (60 + 90) / (2 + 1) = **50.0**, the intended figure
    * roster slots      -> 150 / (4 + 4)       = 18.75
    * mean of per-episode means -> (30 + 90) / 2 = 60.0

    A team with no survivors reports ``nan``, never 0.0: "the team was wiped out" and
    "the team ended on an empty stomach" are different findings and 0.0 says the
    second one.
    """
    episodes = [
        EpisodeStats(
            seed=0,
            returns={team: 0.0 for team in TEAMS},
            starvations={team: 0 for team in TEAMS},
            survivors={PREDATOR: 2, PREY: 0},
            survivor_energy={PREDATOR: 60.0, PREY: 0.0},
        ),
        EpisodeStats(
            seed=1,
            returns={team: 0.0 for team in TEAMS},
            starvations={team: 0 for team in TEAMS},
            survivors={PREDATOR: 1, PREY: 0},
            survivor_energy={PREDATOR: 90.0, PREY: 0.0},
        ),
    ]
    summary = _aggregate(episodes)

    assert summary[f"{PREDATOR}_survivor_energy"] == pytest.approx(50.0)
    assert summary[f"{PREDATOR}_survivor_energy"] != pytest.approx(18.75)
    assert summary[f"{PREDATOR}_survivor_energy"] != pytest.approx(60.0)
    assert summary[f"{PREDATOR}_survivors"] == pytest.approx(1.5)
    # No survivors at all: nan, not zero.
    assert math.isnan(summary[f"{PREY}_survivor_energy"])


def _metric_arena(tmp_path: Path) -> TrainerConfig:
    """Return a crowded short-episode config that reliably wounds, kills and survives.

    Healing is switched off so ``WorldState.damage_dealt`` is monotone: the tests
    below count landed strikes out of that array, and with attribution decay on a row
    can fall as well as rise inside one step, which would make an independent count
    approximate rather than exact.
    """
    config = TrainerConfig.load(CONFIG_DIR / "default.yaml")
    config.env.num_predators = 6
    config.env.num_prey = 12
    config.env.num_obstacles = 0
    config.env.num_food = 6
    config.env.max_cycles = 60
    config.env.arena_size = 30.0
    config.training.iterations = 0
    config.training.runs_root = str(tmp_path)
    config.metabolism = replace(config.metabolism, health_regen=0.0)
    # 12 Prey cannot be encoded in Milestone 8's 8-wide identity one-hot, so this
    # arena declares no identity channel: the block stays present and zeroed, the
    # observation stays OBS_DIM wide, and what these tests measure -- landed
    # strikes and survivor energy read out of the world -- is untouched by it.
    config.identity = IdentityConfig(visible=False)
    return config


def test_strikes_landed_counts_landed_strikes_read_out_of_the_world(
    tmp_path: Path,
) -> None:
    """``strikes_landed`` is tied to the arena, not to the shape of an infos dict.

    The metric exists to separate a wound from a kill, because with damage a landed
    strike no longer implies a death and ``wounds/ep`` is derived as
    ``strikes_landed - captures``. Replacing the source expression with a count of
    ``captures`` survived the entire Milestone 3b suite: ``wounds/ep`` would then read
    exactly **0** -- "damage is not in effect" -- silently.

    So the count is checked against an **independent** one taken out of
    ``WorldState.damage_dealt``: the number of predator rows whose attributed damage
    rose during the step. That array is the one the capture reward is split over, so
    the metric and the incentive cannot disagree without this failing. Under the
    capture mutation the independent count is 8 against a reported 2.
    """
    torch.manual_seed(0)
    trainer = MAPPOTrainer(_metric_arena(tmp_path), device=torch.device("cpu"))
    env = trainer.env
    original_step = env.step
    landed: list[int] = []

    def counting_step(actions: dict) -> tuple:
        """Step the arena, counting attackers whose attributed damage rose."""
        before = env.world.damage_dealt.sum(axis=1).copy()
        result = original_step(actions)
        landed.append(
            int(np.count_nonzero(env.world.damage_dealt.sum(axis=1) - before > 1e-6))
        )
        return result

    env.step = counting_step
    stats = trainer._run_episode(900_000, store=False, random_actions=True)

    assert sum(landed) > 0, "nothing was ever struck, so the metric is untested"
    assert stats.captures > 0, "nothing died, so wounds and kills are not separated"
    assert stats.strikes_landed == sum(landed)
    # And a strike is not a kill: the surplus is what wounds/ep reports.
    assert stats.strikes_landed > stats.captures
    assert stats.strikes_landed - stats.captures > 0


def test_survivor_energy_is_collected_from_survivors_and_not_the_roster(
    tmp_path: Path,
) -> None:
    """The collection, on the world, beside the aggregation on a dict.

    ``test_survivor_energy_is_per_surviving_agent_and_not_per_roster_slot`` pins
    ``_aggregate``'s denominator on hand-built stats and cannot see where the
    numerator came from. Summing over the whole roster instead of over survivors
    survived the whole Milestone 3b suite -- and it inflates without bound, because a
    dead agent's energy row is never zeroed: an eaten prey keeps its stomach.

    Measured here: a captured prey holds 70.15 energy after death, and the roster sum
    exceeds the survivors' by more than that. Prey are the discriminating team on
    purpose -- every predator survives this arena, so a roster sum would agree with
    the survivor sum on the predator side and prove nothing.
    """
    torch.manual_seed(0)
    trainer = MAPPOTrainer(_metric_arena(tmp_path), device=torch.device("cpu"))
    stats = trainer._run_episode(900_000, store=False, random_actions=True)
    world = trainer.env.world

    for team in TEAMS:
        rows = world.team_rows(team, alive_only=False)
        survivors = rows[world.alive[rows]]
        assert survivors.size > 0, team
        assert stats.survivor_energy[team] == pytest.approx(
            float(world.energy[survivors].sum()), abs=1e-4
        ), team

    prey_rows = world.team_rows(PREY, alive_only=False)
    dead = prey_rows[~world.alive[prey_rows]]
    assert dead.size > 0, "no prey died, so the mask was never exercised"
    # The whole point: a corpse keeps its energy, so the roster sum is strictly larger.
    assert float(world.energy[dead].max()) > 0.0
    assert float(world.energy[prey_rows].sum()) > stats.survivor_energy[PREY] + 1.0


def test_the_trainer_exposes_no_reward_coefficient() -> None:
    """No PPO or training knob is a reward coefficient.

    The reward function is committed and reviewed. A trainer that could reach it
    from a config file invites tuning the objective until the curve rises, which
    is the one thing this milestone is built to prevent.

    The forbidden set is **derived from** ``src.envs.rewards`` rather than
    transcribed from it. The hand-written list below is kept as a statement of
    intent, but it did not know about the two radii, so ``herd_radius`` could be
    added to ``MetabolismConfig`` and reached from a YAML file with the suite green
    -- a radius prices the coordination terms exactly as their coefficients do.
    Deriving the set closes the class instead of the three instances: a numeric
    constant added to the reward module is out of the trainer's reach the moment it
    is defined, with no list to remember to update.
    """
    from dataclasses import fields, is_dataclass

    from src.envs import rewards

    config = TrainerConfig()
    names: set[str] = set()
    # Every block a config may set, taken from ``TrainerConfig``'s own fields
    # rather than listed. ``metabolism`` was the only physics-adjacent one named
    # here, so Milestone 5's ``traits`` block and Milestone 7's ``carcass`` block
    # were both outside this guard the moment they were added. The line none of
    # them may cross is the same one: energy rates, per-team traits and the
    # carcass sharing RULE are reachable, and the coefficients that price any of
    # it are not. ``undivided_capture_credit`` decides how many contributors are
    # paid ``CAPTURE_REWARD``; nothing a config can reach decides what it is
    # worth.
    for section in fields(config):
        block = getattr(config, section.name)
        if is_dataclass(block):
            names |= {entry.name for entry in fields(block)}
    forbidden = {
        "capture_reward",
        "pack_proximity_coef",
        "predator_energy_decay",
        "prey_survival_reward",
        "grazing_reward",
        "evasion_reward",
        "death_penalty",
        "starvation_penalty",
        "herd_proximity_coef",
        # Radii price the coordination terms as surely as their coefficients do:
        # widening HERD_RADIUS raises what every grouped prey is paid.
        "pack_radius",
        "herd_radius",
        "herd_threat_radius",
    }
    assert not names & forbidden
    assert not any("reward" in name for name in names)
    assert not any("penalty" in name for name in names)

    # Every numeric module constant in src/envs/rewards.py, by config-key name.
    # PREDATOR and PREY are strings and are excluded, so this is the coefficient
    # and radius set exactly.
    priced = {
        name.lower()
        for name, value in vars(rewards).items()
        if name.isupper() and isinstance(value, (int, float))
    }
    assert forbidden <= priced, sorted(forbidden - priced)
    assert not names & priced, sorted(names & priced)


# --- Milestone 3a: metabolism config and death accounting -------------------


def test_the_metabolism_section_reaches_the_arena(tmp_path: Path) -> None:
    """Every metabolic rate is config, not a literal, and lands in the environment.

    The rates only make sense read against a 20 second episode, and a number that
    can only be checked by editing source is a number nobody checks. Unset fields
    keep the shipped defaults rather than collapsing to zero, which would silently
    switch metabolism off.
    """
    path = tmp_path / "override.yaml"
    path.write_text(
        "metabolism:\n  base_drain: 3.5\n  food_respawn_steps: 7\n", encoding="utf-8"
    )
    config = TrainerConfig.load(path)
    assert config.metabolism.base_drain == 3.5
    assert config.metabolism.food_respawn_steps == 7
    assert config.metabolism.graze_energy == MetabolismConfig().graze_energy
    assert config.metabolism.base_drain != MetabolismConfig().base_drain

    config.training.runs_root = str(tmp_path)
    config.env.max_cycles = 4
    trainer = MAPPOTrainer(config)
    assert trainer.env.metabolism == config.metabolism
    # And it travels with the weights, so a run can be replayed in the arena it
    # was actually trained in rather than in today's defaults.
    assert asdict(config)["metabolism"]["base_drain"] == 3.5


def test_a_mistyped_metabolic_rate_is_an_error_not_a_default() -> None:
    """The new section gets the same treatment as every other: no silent typos."""
    with pytest.raises(ValueError, match="unknown"):
        _from_mapping(MetabolismConfig, {"base_drian": 9.0})


def test_no_shipped_config_makes_resting_survivable() -> None:
    """Every YAML under ``configs/`` keeps ``rest_regen < base_drain``.

    The companion to ``MetabolismConfig.__post_init__``, and deliberately not a
    duplicate of it. The dataclass guard refuses the rates; this checks the files
    that supply them, and it checks the *file's own numbers* rather than whatever
    the dataclass defaulted to -- deleting the ``metabolism:`` block from
    ``configs/default.yaml`` would otherwise leave this passing on shipped
    defaults while the config it claims to cover said nothing.

    Both halves are needed because they fail on different mistakes: the guard
    catches a bad rate reaching the arena from anywhere, this catches a shipped
    config drifting away from the design property or quietly losing its block.
    Set ``rest_regen: 12.0`` in ``configs/default.yaml`` and both fail.
    """
    paths = sorted(CONFIG_DIR.glob("*.yaml"))
    assert paths, "no configs found, so this test checked nothing"
    with_block = 0
    for path in paths:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        metabolism = TrainerConfig.load(path).metabolism
        assert metabolism.rest_regen < metabolism.base_drain, path.name
        block = raw.get("metabolism")
        if block is None:
            continue
        # The values asserted above came out of this file, not out of the
        # dataclass. Only the keys the file actually sets are compared.
        for key, value in block.items():
            assert getattr(metabolism, key) == value, f"{path.name}:{key}"
        assert {"rest_regen", "base_drain"} <= set(block), path.name
        with_block += 1
    assert with_block, "no config sets metabolism, so no file's rates were read"


def test_the_reward_decomposition_is_exact_and_per_agent_normalized() -> None:
    """``scripts/reward_decomposition.py`` reproduces the arena's own rewards.

    The instrument that produces the milestone's headline number, so it is checked
    against the thing it measures rather than against a re-derivation: the split is
    summed and compared to the reward ``ApexMatrixEnv.step`` actually returned, and
    its net return is compared to the trainer's own accumulation
    (``rewards.sum() / runner.n_team``, per ``MAPPOTrainer._run_episode``).

    The roster drains during this episode, which is the point. Divide by the living
    count instead of the full roster -- the mistake that produced a 4.00x error in a
    reported share -- and the second assertion in the loop fails.
    """
    from scripts.reward_decomposition import Decomposition

    environment = ApexMatrixEnv(
        num_predators=2,
        num_prey=4,
        num_obstacles=2,
        num_food=3,
        max_cycles=200,
        arena_size=80.0,
    )
    environment.reset(seed=900_000)
    rng = np.random.default_rng(0)
    rosters = {PREDATOR: environment.num_predators, PREY: environment.num_prey}
    tally = Decomposition(rosters)
    trainer_returns = {team: 0.0 for team in rosters}
    deaths = 0
    while environment.agents:
        actions = {
            agent_id: rng.uniform(-1.0, 1.0, size=ENV_ACTION_DIM).astype(np.float32)
            for agent_id in environment.agents
        }
        _, rewards, terminations, _, infos = environment.step(actions)
        tally.add_step(environment.world, infos, rewards)
        for team, roster in rosters.items():
            paid = sum(
                value for name, value in rewards.items() if name.startswith(team)
            )
            trainer_returns[team] += paid / roster
        deaths += sum(1 for done in terminations.values() if done)
    tally.episodes += 1

    assert tally.agent_steps > 0
    assert deaths > 0, "nobody died, so the full-roster divisor was never stressed"
    # Exact, not close: the split is differences of calls into the shipped reward
    # function, so any residual at all means it is measuring something else.
    assert tally.max_residual == 0.0
    for team, roster in rosters.items():
        measured = tally.per_agent_episode(team, tally.net[team])
        assert measured == pytest.approx(trainer_returns[team], abs=1e-6), team
        assert measured * roster == pytest.approx(tally.net[team], abs=1e-6), team
        assert sum(tally.totals[team].values()) == pytest.approx(
            tally.net[team], abs=1e-9
        ), team


def test_the_decomposition_prints_both_denominators_and_both_columns(capsys) -> None:
    """The output states its normalization and shows the mismatch it guards against.

    The requirement is on what the instrument *emits*, so this reads the printed
    report rather than the constants behind it. The per-agent column, the team-total
    column and both denominators are all on the line, which is what makes a
    per-agent numerator over a team-total denominator visible instead of plausible.
    Correctness of the numbers is the exactness test above; this is coverage of the
    reporting path.
    """
    from scripts.reward_decomposition import NORMALIZATION, Decomposition, _print_team

    tally = Decomposition({PREDATOR: 4, PREY: 8})
    tally.episodes = 2
    tally.totals[PREDATOR]["capture"] = 80.0
    tally.totals[PREDATOR]["pack"] = 16.0
    tally.net[PREDATOR] = 96.0
    tally.gross_positive[PREDATOR] = 96.0

    print(NORMALIZATION)
    _print_team(PREDATOR, tally)
    printed = capsys.readouterr().out

    assert "PER AGENT PER EPISODE" in printed
    assert "%net" in printed and "%gross" in printed
    # 16.0 over a roster of 4 across 2 episodes is 2.0 per agent-episode and 8.0 as
    # a team total, against a net return of 96 / 4 / 2 = 12.0 per agent-episode:
    # 16.7%. Dividing the per-agent 2.0 by the team total 48.0 would print 4.2%.
    assert "2.0000" in printed and "8.0000" in printed
    assert "16.7%" in printed
    assert "4.2%" not in printed


def test_deaths_are_reported_split_by_cause_and_team(tmp_path: Path) -> None:
    """Every dead agent is attributed to exactly one cause, per team.

    A run where Prey mostly starve and a run where Prey are mostly eaten are
    completely different outcomes with the same total death count, so the two are
    carried separately from ``infos`` all the way to ``metrics.csv``. Run on the
    shipped 200 step horizon rather than the 12 step unit-test config, because
    nothing can starve inside 12 steps and the split would be untested.
    """
    config = TrainerConfig.load(CONFIG_DIR / "default.yaml")
    config.training.runs_root = str(tmp_path)
    trainer = MAPPOTrainer(config)
    stats = trainer._run_episode(seed=900_000, store=False)

    assert set(stats.starvations) == set(TEAMS)
    assert set(stats.survivors) == set(TEAMS)
    assert sum(stats.starvations.values()) > 0, "nothing starved, so nothing is tested"

    rosters = {
        PREDATOR: config.env.num_predators,
        PREY: config.env.num_prey,
    }
    # Predators can only die of hunger; Prey can die either way. Together the two
    # causes must account for every missing agent exactly once.
    assert stats.starvations[PREDATOR] + stats.survivors[PREDATOR] == rosters[PREDATOR]
    assert (
        stats.starvations[PREY] + stats.captures + stats.survivors[PREY]
        == rosters[PREY]
    )
    for team in TEAMS:
        assert 0 <= stats.survivors[team] <= rosters[team]


# --- Buffer and masking -----------------------------------------------------


def test_buffer_preallocates_the_documented_shapes_on_the_training_device() -> None:
    """Storage is fixed-size, on the compute device, and shaped as documented."""
    buffer = _buffer(capacity=7, n_team=3)
    device = default_device()
    assert buffer.observations.shape == (7, 3, OBS_DIM)
    assert buffer.states.shape == (7, STATE_DIM)
    assert buffer.actions.shape == (7, 3, ACTION_DIM)
    assert buffer.log_probs.shape == (7, 3)
    assert buffer.rewards.shape == (7, 3)
    assert buffer.values.shape == (7, 3)
    assert buffer.valid.shape == (7, 3)
    assert buffer.episode_dones.shape == (7,)
    for tensor in (buffer.observations, buffer.rewards, buffer.valid):
        assert tensor.device.type == device.type


def _fill_episode(buffer: TeamRolloutBuffer, garbage: float) -> None:
    """Store a 6 step episode in which slot 1 is captured on step 2.

    Slots that hold no transition are filled with ``garbage`` rather than zeros,
    so any loss term that fails to mask them cannot possibly agree with the
    zero-filled twin.
    """
    device = buffer.device
    generator = torch.Generator(device="cpu").manual_seed(11)
    for step in range(6):
        alive = torch.tensor([True, step <= 2], device=device)
        payload = torch.rand((2, OBS_DIM), generator=generator).to(device)
        actions = torch.rand((2, ACTION_DIM), generator=generator).to(device) * 2 - 1
        log_probs = torch.rand(2, generator=generator).to(device) - 2.0
        rewards = torch.rand(2, generator=generator).to(device)
        dead = ~alive
        payload[dead] = garbage
        actions[dead] = garbage
        log_probs[dead] = garbage
        rewards[dead] = garbage
        buffer.add(
            observations=payload,
            state=torch.full((STATE_DIM,), 0.1 * step, device=device),
            actions=actions,
            log_probs=log_probs,
            rewards=rewards,
            value=torch.tensor(0.25 * step, device=device),
            valid=alive,
            agent_dones=torch.tensor([False, step == 2], device=device),
            episode_done=step == 5,
        )


def test_dead_slots_cannot_reach_any_loss_term() -> None:
    """Masked slots are excluded from GAE, normalization and every gradient.

    A dead agent's slot contributing to a mean is a silent corruption of the
    gradient: it biases every loss by a factor that depends on how many agents
    happened to be alive. The check is a twin buffer -- identical on the valid
    slots, absurd on the invalid ones -- which must produce a bit-identical
    batch and bit-identical parameters after a real PPO update.
    """
    zeros, absurd = _buffer(), _buffer()
    _fill_episode(zeros, garbage=0.0)
    _fill_episode(absurd, garbage=1.0e6)
    for buffer in (zeros, absurd):
        buffer.compute_gae(gamma=0.99, gae_lambda=0.95)

    left, right = zeros.flatten_valid(), absurd.flatten_valid()
    # 6 steps for slot 0 plus 3 steps for slot 1 before it dies.
    assert left["advantages"].numel() == 9
    for key in left:
        assert torch.equal(left[key], right[key]), f"{key} leaked a masked slot"

    config = _tiny_config(Path("."))
    config.env.num_prey = 2
    outcomes = []
    for buffer in (zeros, absurd):
        torch.manual_seed(3)
        runner = TeamRunner(
            team=PREY,
            agent_ids=["prey_0", "prey_1"],
            config=config,
            state_dim=STATE_DIM,
            device=default_device(),
            trainable=True,
        )
        runner.buffer = buffer
        torch.manual_seed(5)
        runner.update()
        outcomes.append(runner.parameter_snapshot())
    for name, parameter in outcomes[0].items():
        assert torch.equal(parameter, outcomes[1][name]), f"{name} saw a dead slot"


def test_gae_stops_at_a_mid_episode_death_and_matches_hand_arithmetic() -> None:
    """The backward recursion is checked against numbers computed by hand."""
    buffer = _buffer(capacity=3, n_team=2)
    device = buffer.device
    gamma, gae_lambda = 0.9, 0.8
    rewards = [(1.0, 4.0), (2.0, 5.0), (3.0, 0.0)]
    values = [0.5, 1.0, 2.0]
    for step in range(3):
        buffer.add(
            observations=torch.zeros((2, OBS_DIM), device=device),
            state=torch.zeros(STATE_DIM, device=device),
            actions=torch.zeros((2, ACTION_DIM), device=device),
            log_probs=torch.zeros(2, device=device),
            rewards=torch.tensor(rewards[step], device=device),
            value=torch.tensor(values[step], device=device),
            valid=torch.tensor([True, step <= 1], device=device),
            agent_dones=torch.tensor([False, step == 1], device=device),
            episode_done=step == 2,
        )
    buffer.compute_gae(gamma, gae_lambda)

    # Slot 0 survives to truncation, so its chain runs the full three steps.
    survivor_2 = 3.0 - 2.0
    survivor_1 = (2.0 + gamma * 2.0 - 1.0) + gamma * gae_lambda * survivor_2
    survivor_0 = (1.0 + gamma * 1.0 - 0.5) + gamma * gae_lambda * survivor_1
    # Slot 1 is captured on step 1: no bootstrap past its own death, and step 2
    # is not its transition at all.
    victim_1 = 5.0 - 1.0
    victim_0 = (4.0 + gamma * 1.0 - 0.5) + gamma * gae_lambda * victim_1

    advantages = buffer.advantages[:3].tolist()
    assert advantages[0] == pytest.approx([survivor_0, victim_0], abs=1e-5)
    assert advantages[1] == pytest.approx([survivor_1, victim_1], abs=1e-5)
    assert advantages[2] == pytest.approx([survivor_2, 0.0], abs=1e-5)
    # Nothing survives in a slot that held no transition.
    assert buffer.returns[2, 1].item() == 0.0


def test_close_episode_bounds_a_team_that_was_wiped_out_early() -> None:
    """A team whose last transition precedes the arena's end still gets a done.

    Otherwise the backward recursion would treat the first step of the next
    episode as the successor of this one.
    """
    buffer = _buffer(capacity=3, n_team=1)
    device = buffer.device
    for step in range(2):
        buffer.add(
            observations=torch.zeros((1, OBS_DIM), device=device),
            state=torch.zeros(STATE_DIM, device=device),
            actions=torch.zeros((1, ACTION_DIM), device=device),
            log_probs=torch.zeros(1, device=device),
            rewards=torch.zeros(1, device=device),
            value=torch.zeros((), device=device),
            valid=torch.ones(1, dtype=torch.bool, device=device),
            agent_dones=torch.zeros(1, dtype=torch.bool, device=device),
            episode_done=False,
        )
    assert not bool(buffer.episode_dones[:2].any())
    buffer.close_episode(start=0)
    assert bool(buffer.episode_dones[1])
    # A team that stored nothing this episode must not retro-mark an older step.
    buffer.close_episode(start=buffer.position)
    assert int(buffer.episode_dones[:2].sum()) == 1


# --- Team separation --------------------------------------------------------


def test_predator_and_prey_do_not_share_a_single_weight(tmp_path: Path) -> None:
    """Opposed objectives, opposed returns, separate parameters."""
    trainer = MAPPOTrainer(_tiny_config(tmp_path))
    predator = trainer.runners[PREDATOR].policy
    prey = trainer.runners[PREY].policy
    shared = {id(parameter) for parameter in predator.parameters()} & {
        id(parameter) for parameter in prey.parameters()
    }
    assert not shared
    # Separate critics too: the state is shared, the value function is not,
    # because the two teams' returns are opposed.
    assert predator.critic is not prey.critic
    assert predator.critic.state_dim == prey.critic.state_dim == trainer.state_dim


def _actor_parameter_count(runner: TeamRunner) -> int:
    """Total number of weights in the team's actor.

    The actor only: the centralized critic reads ``global_state_dim``, which is
    a function of the whole population, so its width legitimately grows with the
    roster. The actor reads one agent's local observation and must not.
    """
    return sum(parameter.numel() for parameter in runner.policy.actor.parameters())


def test_a_team_shares_one_actor_across_its_agents(tmp_path: Path) -> None:
    """Parameter sharing across a homogeneous team, asserted rather than implied.

    What stood here asserted only slot bookkeeping -- ``n_team``, ``slot_of``,
    ``buffer.n_team`` -- and never once touched ``runner.policy``, so it survived
    giving every agent its own independently initialised network: the slots and
    the buffer width are identical either way. Each assertion below fails under
    that substitution.
    """
    trainer = MAPPOTrainer(_tiny_config(tmp_path))
    runner = trainer.runners[PREY]
    assert runner.n_team == 3
    assert len(runner.slot_of) == 3
    assert sorted(runner.slot_of.values()) == [0, 1, 2]
    assert runner.buffer.n_team == runner.n_team

    # 1. The shared policy is the object that actually trains. Give every agent
    #    its own network, or point the optimizer at a copy, and ``runner.policy``
    #    stays bit-identical across a whole run while the team still reports
    #    losses -- a trained team whose shared policy never moved.
    before = runner.parameter_snapshot()
    trainer.train()
    after = runner.parameter_snapshot()
    assert any(
        not torch.equal(parameter, after[name]) for name, parameter in before.items()
    ), "the shared policy never moved, so something else is being trained"

    # 2. And it is the *only* thing the optimizer reaches: exactly the shared
    #    policy's tensors, nothing per-agent and nothing extra.
    shared = {id(parameter) for parameter in runner.policy.parameters()}
    optimized = {
        id(parameter)
        for group in runner.optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimized == shared

    # 3. The actor does not grow with the roster. Doubling the team doubles the
    #    slots and leaves the actor's weight count alone; per-agent actors would
    #    double it, which is the whole cost MAPPO's parameter sharing avoids.
    wide = _tiny_config(tmp_path / "wide")
    wide.env.num_prey = 6
    wide_runner = MAPPOTrainer(wide).runners[PREY]
    assert wide_runner.n_team == 2 * runner.n_team
    assert _actor_parameter_count(wide_runner) == _actor_parameter_count(runner)


# --- The two levers the experiments depend on -------------------------------


def test_a_zero_learning_rate_update_leaves_every_parameter_untouched(
    tmp_path: Path,
) -> None:
    """The degenerate control really is degenerate.

    Experiment 3 destroys the learning signal with ``learning_rate: 0.0``. If an
    Adam step at ``lr = 0`` moved a parameter by even a rounding error, the
    control would no longer be a control. The same test also runs the live
    learning rate, so it can fail for the opposite reason -- a trainer that
    never updates anything would pass the first half and fail the second.
    """
    frozen = _tiny_config(tmp_path / "frozen", train_prey=False)
    frozen.ppo.learning_rate = 0.0
    trainer = MAPPOTrainer(frozen)
    before = trainer.runners[PREDATOR].parameter_snapshot()
    trainer.train()
    after = trainer.runners[PREDATOR].parameter_snapshot()
    for name, parameter in before.items():
        assert torch.equal(parameter, after[name]), f"{name} moved at lr=0"

    live = _tiny_config(tmp_path / "live", train_prey=False)
    live.ppo.learning_rate = 3.0e-4
    trainer = MAPPOTrainer(live)
    before = trainer.runners[PREDATOR].parameter_snapshot()
    trainer.train()
    after = trainer.runners[PREDATOR].parameter_snapshot()
    moved = [
        name
        for name, parameter in before.items()
        if not torch.equal(parameter, after[name])
    ]
    assert moved, "no parameter moved at a live learning rate"


def test_a_frozen_team_acts_but_never_learns(tmp_path: Path) -> None:
    """``train_prey: false`` freezes Prey while Predators still update.

    This is the lever that makes experiments 1 and 2 stationary. If the frozen
    side drifted, the task would still be co-evolutionary and a rising curve
    would prove nothing.
    """
    trainer = MAPPOTrainer(
        _tiny_config(tmp_path, train_predators=True, train_prey=False)
    )
    predator_before = trainer.runners[PREDATOR].parameter_snapshot()
    prey_before = trainer.runners[PREY].parameter_snapshot()
    trainer.train()
    prey_after = trainer.runners[PREY].parameter_snapshot()
    predator_after = trainer.runners[PREDATOR].parameter_snapshot()

    for name, parameter in prey_before.items():
        assert torch.equal(parameter, prey_after[name]), f"frozen prey {name} moved"
    assert any(
        not torch.equal(parameter, predator_after[name])
        for name, parameter in predator_before.items()
    )
    # A frozen team still acts, so it still produces transitions to feed the
    # trained team's environment.
    assert trainer.runners[PREY].buffer.position > 0
    assert trainer.runners[PREY].update() == {}


# --- End to end -------------------------------------------------------------


def test_training_runs_on_the_gpu_when_the_machine_has_one(tmp_path: Path) -> None:
    """Policies, buffers and the update all live on CUDA, not just nearby.

    Written to be able to fail: the device test that stood here asserted
    ``CPU == CPU`` on a machine with an idle RTX 5080 and therefore could never
    have failed. This one skips when there is genuinely no GPU and otherwise
    demands one.
    """
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device present")
    trainer = MAPPOTrainer(_tiny_config(tmp_path))
    assert trainer.device.type == "cuda"
    for runner in trainer.runners.values():
        assert all(parameter.is_cuda for parameter in runner.policy.parameters())
        assert runner.buffer.observations.is_cuda
        assert runner.buffer.advantages.is_cuda
    summary = trainer.train()
    assert summary["device"].startswith("cuda")
    assert summary["peak_vram_bytes"] > 0


def test_a_short_run_produces_finite_metrics_and_no_nans(tmp_path: Path) -> None:
    """No NaN reaches a loss, an advantage or the metrics file."""
    trainer = MAPPOTrainer(_tiny_config(tmp_path))
    summary = trainer.train()
    for runner in trainer.runners.values():
        for tensor in (runner.buffer.advantages, runner.buffer.returns):
            assert torch.isfinite(tensor).all()
        for parameter in runner.policy.parameters():
            assert torch.isfinite(parameter).all()
    for block in ("baseline_uniform_random", "baseline_untrained_policy", "final_eval"):
        assert all(math.isfinite(value) for value in summary[block].values())


def test_metrics_csv_carries_every_column_the_order_requires(tmp_path: Path) -> None:
    """M2.5's list, by name, with the frozen team's loss columns left empty."""
    config = _tiny_config(tmp_path, train_predators=True, train_prey=False)
    trainer = MAPPOTrainer(config)
    trainer.train()
    path = trainer.run_dir / "metrics.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert list(rows[0]) == list(METRIC_COLUMNS)
    assert len(rows) == config.training.iterations
    required = (
        "predator_return",
        "prey_return",
        "episode_length",
        "captures_per_episode",
        "predator_policy_loss",
        "predator_value_loss",
        "predator_entropy",
        "predator_approx_kl",
        "predator_clip_fraction",
        "predator_starvations_per_episode",
        "prey_starvations_per_episode",
        "predator_survivors",
        "prey_survivors",
    )
    for column in required:
        assert math.isfinite(float(rows[-1][column])), column
    # The frozen team has no update, so it has no losses to report. An empty
    # cell is honest; a zero would look like a measurement.
    for column in ("prey_policy_loss", "prey_approx_kl", "prey_entropy"):
        assert rows[-1][column] == ""
    assert (trainer.run_dir / "summary.json").exists()


# Layout 1230 of the shipped experiment config: the untrained Predators catch two
# of the eight Prey, so the roster divisor (8) and the survivor divisor (8 falling
# to 6) give answers 2.21 apart. Any layout where nobody dies makes the two
# divisors identical and the test worthless, so the death is asserted below.
DEATH_LAYOUT_SEED = 1230


def test_episode_returns_are_normalized_by_roster_size(tmp_path: Path) -> None:
    """Team reward is divided by the roster, not by the survivors.

    Rewritten: the version that stood here asserted a lower bound on the
    PREDATOR return, and Predators never die, so ``n_team`` and ``len(live)``
    were the same number and swapping one for the other changed nothing it
    measured. It also asserted ``stats.length == max_cycles or stats.length > 0``,
    which is a tautology.

    This runs on PREY, on a layout where two of them are eaten, and checks the
    reported return against both candidate divisors computed from the raw
    per-step rewards the environment handed back. Only one of the two answers can
    be right and they differ by 2.21.

    The horizon assertion that stood here -- ``stats.length == max_cycles``, on
    the grounds that Predators never die -- was retired by Milestone 3a, which
    lets a Predator starve. It is replaced by the invariant that actually ties
    the recording to the statistic: one recorded step per counted step. The
    survivor divisor now skips steps with no live Prey, because starvation can
    empty the team and those steps contribute zero to either divisor anyway.
    """
    config = TrainerConfig.load(CONFIG_DIR / "exp1_predators_vs_frozen_prey.yaml")
    config.training.runs_root = str(tmp_path)
    trainer = MAPPOTrainer(config)
    roster = trainer.runners[PREY].n_team

    step = trainer.env.step
    reward_sums: list[float] = []
    live_counts: list[int] = []

    def recording_step(actions: dict[str, object]) -> tuple[object, ...]:
        """Capture the Prey reward total and live count of each step."""
        live_counts.append(
            sum(1 for agent_id in trainer.env.agents if agent_id.startswith(PREY))
        )
        result = step(actions)
        rewards = result[1]
        reward_sums.append(
            float(
                sum(
                    reward
                    for agent_id, reward in rewards.items()
                    if agent_id.startswith(PREY)
                )
            )
        )
        return result

    trainer.env.step = recording_step
    stats = trainer._run_episode(seed=DEATH_LAYOUT_SEED, store=False)

    assert len(reward_sums) == stats.length
    assert stats.length <= config.env.max_cycles
    # Without a death the two divisors coincide and this test proves nothing.
    assert stats.captures >= 1
    assert min(live_counts) < roster

    by_roster = sum(total / roster for total in reward_sums)
    by_survivors = sum(
        total / live for total, live in zip(reward_sums, live_counts) if live
    )
    assert abs(by_roster - by_survivors) > 1.0, "the two divisors must disagree"
    assert stats.returns[PREY] == pytest.approx(by_roster, abs=1e-4)
    assert stats.returns[PREY] != pytest.approx(by_survivors, abs=1e-4)


# --- The PPO core, pinned ---------------------------------------------------
#
# Eight deliberate mutations of ``update`` and ``_minibatch_step`` -- including a
# sign-flipped policy loss, which is MAPPO climbing the wrong direction -- left
# all sixteen of this module's tests green. Everything below exists because of
# that. Each test names the mutation it was built to catch.


def _runner(tmp_path: Path, n_team: int = 2, **ppo: object) -> TeamRunner:
    """Return one trainable TeamRunner on the real device, with PPO overrides.

    Deterministic: the policy is initialised under a fixed seed, so two runners
    built with the same ``n_team`` are bit-identical and can be compared.
    """
    config = _tiny_config(tmp_path)
    config.env.num_prey = n_team
    for key, value in ppo.items():
        setattr(config.ppo, key, value)
    torch.manual_seed(17)
    return TeamRunner(
        team=PREY,
        agent_ids=[f"prey_{index}" for index in range(n_team)],
        config=config,
        state_dim=STATE_DIM,
        device=default_device(),
        trainable=True,
    )


def _consistent_batch(
    runner: TeamRunner, rows: int = 16, seed: int = 23
) -> dict[str, torch.Tensor]:
    """Return a minibatch whose stored log-probs are the policy's own.

    This reproduces the one invariant a real rollout guarantees: the actions were
    drawn from this policy and ``log_probs`` is the log-probability of those exact
    actions, so the importance ratio is 1 until a parameter moves.
    """
    device = runner.device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    observations = torch.rand((rows, OBS_DIM), generator=generator) * 2.0 - 1.0
    states = torch.rand((rows, STATE_DIM), generator=generator) * 2.0 - 1.0
    returns = torch.rand(rows, generator=generator)
    torch.manual_seed(seed)
    actions, log_probs = runner.policy.act(observations.to(device))
    return {
        "observations": observations.to(device),
        "states": states.to(device),
        "actions": actions,
        "log_probs": log_probs,
        "returns": returns.to(device),
        "values": torch.zeros(rows, device=device),
    }


def _grad_norm(module: nn.Module) -> float:
    """Total L2 norm of the gradients currently sitting on ``module``."""
    grads = [
        torch.linalg.vector_norm(parameter.grad.detach())
        for parameter in module.parameters()
        if parameter.grad is not None
    ]
    if not grads:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack(grads)))


def _record_minibatches(runner: TeamRunner) -> list[dict[str, object]]:
    """Patch ``_minibatch_step`` to log its arguments and result, in order."""
    log: list[dict[str, object]] = []
    original = runner._minibatch_step

    def recording(
        batch: dict[str, torch.Tensor], advantages: torch.Tensor, rows: torch.Tensor
    ) -> dict[str, float]:
        metrics = original(batch, advantages, rows)
        log.append(
            {
                "rows": rows.detach().clone(),
                "advantages": advantages.detach().clone(),
                "metrics": metrics,
            }
        )
        return metrics

    runner._minibatch_step = recording
    return log


def test_the_first_minibatch_of_the_first_iteration_cannot_have_moved(
    tmp_path: Path,
) -> None:
    """``approx_kl`` and ``clip_fraction`` are exactly 0 before any step is taken.

    The policy being scored is the policy that acted, so on the very first
    minibatch of the very first epoch the importance ratio is 1 by construction
    and both diagnostics are 0. Any other value means the stored
    ``(action, log_prob)`` pair does not describe the same event.

    That is the log-probability defect in a single number. Built on the old ``act``,
    which clamped the action and kept the log-probability of the unclamped draw,
    this reports ``approx_kl = 0.948`` with **30.0%** of the minibatch clipped
    before one parameter has moved -- measured on the first of 80 minibatches,
    500 of the
    4,000 predator transitions in one iteration of
    ``configs/exp1_predators_vs_frozen_prey.yaml``, by
    ``scripts/f10_first_minibatch.py``. No test in the suite noticed.
    """
    trainer = MAPPOTrainer(_tiny_config(tmp_path))
    runner = trainer.runners[PREDATOR]
    trainer._collect()
    log = _record_minibatches(runner)
    runner.update()

    assert len(log) == runner.ppo.epochs * runner.ppo.minibatches
    first = log[0]["metrics"]
    assert abs(first["approx_kl"]) < 1e-6, first["approx_kl"]
    assert first["clip_fraction"] == 0.0, first["clip_fraction"]
    # And not because these two numbers are simply always zero: once real
    # gradient steps have been taken, the policy has moved and they report it.
    assert any(
        entry["metrics"]["approx_kl"] > 1e-6 for entry in log[1:]
    ), "the diagnostics never move, so zero on the first minibatch proves nothing"


@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_the_policy_gradient_follows_the_sign_of_the_advantage(
    tmp_path: Path, sign: float
) -> None:
    """A positive advantage must raise the log-prob of the action that earned it.

    Mutation this exists for: ``-torch.min`` -> ``+torch.min`` in
    ``_minibatch_step``, i.e. MAPPO ascending its own loss and optimizing away
    from reward. Sixteen of sixteen tests still passed. The value and entropy
    terms are switched off so nothing but the policy loss can move the actor.
    """
    runner = _runner(tmp_path, value_coef=0.0, entropy_coef=0.0, learning_rate=1e-2)
    batch = _consistent_batch(runner)
    before = batch["log_probs"].detach().clone()
    rows = torch.arange(before.numel(), device=runner.device)
    advantages = torch.full_like(before, sign)

    runner._minibatch_step(batch, advantages, rows)
    after, _, _ = runner.policy.evaluate_actions(
        batch["observations"], batch["states"], batch["actions"]
    )
    change = float((after.detach() - before).mean())
    assert change * sign > 0.0, f"advantage {sign:+.0f} moved log-prob {change:+.5f}"


def test_the_clipped_surrogate_stops_a_runaway_positive_ratio(tmp_path: Path) -> None:
    """Outside the trust region the surrogate is flat, so no step is taken.

    Mutation this exists for: deleting ``ratio.clamp(1 - clip, 1 + clip)`` from
    the surrogate. With a stored log-prob 5 nats below the policy's own the ratio
    is e^5 = 148 against a clip range of 0.2, so the clipped branch wins the
    ``min``, that branch is constant in the parameters, and the actor must receive
    exactly zero gradient with the loss pinned at ``-(1 + clip)``. Unclipped the
    loss is -148 and the gradient is 148x the in-region scale.
    """
    runner = _runner(tmp_path, value_coef=0.0, entropy_coef=0.0, clip_range=0.2)
    batch = _consistent_batch(runner)
    batch["log_probs"] = batch["log_probs"] - 5.0
    rows = torch.arange(batch["log_probs"].numel(), device=runner.device)
    advantages = torch.full_like(batch["log_probs"], 1.0)

    metrics = runner._minibatch_step(batch, advantages, rows)
    assert metrics["policy_loss"] == pytest.approx(-1.2, rel=1e-5)
    assert metrics["clip_fraction"] == 1.0
    assert _grad_norm(runner.policy.actor) == 0.0


def test_the_clipped_surrogate_stops_a_runaway_negative_ratio(tmp_path: Path) -> None:
    """The lower clip bound binds too, on the other sign of the advantage.

    Mirror of the test above, same mutation: the ratio is e^-5 = 0.0067 against a
    negative advantage, so ``min`` selects ``(1 - clip) * A = -0.8``, the loss is
    pinned at ``+0.8`` and the actor gradient is zero. This pins the lower bound
    of the clamp, which the positive case never touches.
    """
    runner = _runner(tmp_path, value_coef=0.0, entropy_coef=0.0, clip_range=0.2)
    batch = _consistent_batch(runner)
    batch["log_probs"] = batch["log_probs"] + 5.0
    rows = torch.arange(batch["log_probs"].numel(), device=runner.device)
    advantages = torch.full_like(batch["log_probs"], -1.0)

    metrics = runner._minibatch_step(batch, advantages, rows)
    assert metrics["policy_loss"] == pytest.approx(0.8, rel=1e-5)
    assert metrics["clip_fraction"] == 1.0
    assert _grad_norm(runner.policy.actor) == 0.0


def test_a_runaway_gradient_is_clipped_to_max_grad_norm(tmp_path: Path) -> None:
    """No update takes a step whose gradient norm exceeds ``max_grad_norm``.

    Mutation this exists for: deleting the ``clip_grad_norm_`` call. The two
    runners are bit-identical and see the same batch; only the ceiling differs.
    Adam does not clear gradients, so what is left on the parameters after the
    step is what the optimizer actually stepped on.
    """
    tight = _runner(tmp_path / "tight", value_coef=0.0, entropy_coef=0.0)
    loose = _runner(tmp_path / "loose", value_coef=0.0, entropy_coef=0.0)
    tight.ppo.max_grad_norm = 0.5
    loose.ppo.max_grad_norm = 1.0e9
    tight_batch = _consistent_batch(tight)
    loose_batch = _consistent_batch(loose)
    assert torch.equal(tight_batch["actions"], loose_batch["actions"])
    rows = torch.arange(tight_batch["log_probs"].numel(), device=tight.device)
    # Four orders of magnitude past the ceiling.
    advantages = torch.full_like(tight_batch["log_probs"], 1.0e4)

    tight._minibatch_step(tight_batch, advantages, rows)
    loose._minibatch_step(loose_batch, advantages, rows)
    assert _grad_norm(tight.policy) == pytest.approx(0.5, rel=1e-4)
    # The ceiling is load-bearing: unclipped, the same gradient is enormous.
    assert _grad_norm(loose.policy) > 1.0e3


def test_the_entropy_term_is_a_bonus_and_not_a_penalty(tmp_path: Path) -> None:
    """The entropy term must push ``log_std`` up, never down.

    Mutation this exists for: ``- self.ppo.entropy_coef * entropy_mean`` ->
    ``+ self.ppo.entropy_coef * entropy_mean`` in ``_minibatch_step``, which turns
    the exploration bonus into an exploration *penalty* and so actively drives the
    mode collapse the bonus exists to prevent in the first place. All 28
    tests still passed: not one of them constrained the *sign* of that term's
    effect, only that the number it reports is finite.

    Nothing else here can move ``log_std``: the policy loss is inert under a zero
    advantage, the value loss is switched off by ``value_coef = 0``, and a
    Gaussian's entropy depends on ``log_std`` alone, so the entropy gradient
    reaches that parameter and no other.
    """
    runner = _runner(tmp_path, value_coef=0.0, entropy_coef=0.5, learning_rate=1e-2)
    batch = _consistent_batch(runner)
    rows = torch.arange(batch["log_probs"].numel(), device=runner.device)
    advantages = torch.zeros_like(batch["log_probs"])
    before = runner.policy.log_std.detach().clone()

    metrics = runner._minibatch_step(batch, advantages, rows)

    assert metrics["policy_loss"] == 0.0, "the policy loss was not inert"
    assert metrics["value_loss"] > 0.0, "the value loss is present but unweighted"
    change = float((runner.policy.log_std.detach() - before).mean())
    assert change > 0.0, f"the entropy term moved log_std {change:+.5f}, i.e. downward"


def test_the_reported_entropy_is_the_entropy_of_the_current_policy(
    tmp_path: Path,
) -> None:
    """The ``entropy`` metric is measured, not a constant that looks plausible.

    Mutation this exists for: hardwiring ``"entropy"`` in ``_minibatch_step`` to
    ``3.6757543087005615``. That is exactly what the column reads at the committed
    ``log_std_init = -0.5`` over 4 channels, and exactly what all 240 rows of
    experiment 3 report -- so a dead metric is indistinguishable from the shipped
    degenerate control by inspection. All 28 tests still passed. The entropy column
    is where the headline result is read off -- entropy *rising* 3.727 -> 4.386
    over experiment 2, in 3/3 seeds -- so a column that cannot move would invent
    that result silently.

    A diagonal Gaussian's differential entropy is
    ``sum_channels(0.5 * log(2 * pi * e) + log_std)`` in closed form, so this pins
    the reported value at two different ``log_std`` settings rather than merely
    asserting that it changes. The learning rate is zero, so the only thing that
    moves between the two rounds is the assignment below.
    """
    runner = _runner(tmp_path, value_coef=0.0, entropy_coef=0.0, learning_rate=0.0)
    batch = _consistent_batch(runner)
    rows = torch.arange(batch["log_probs"].numel(), device=runner.device)
    advantages = torch.zeros_like(batch["log_probs"])
    per_channel = 0.5 * math.log(2.0 * math.pi * math.e)

    reported: list[float] = []
    for log_std in (-0.5, 0.25):
        with torch.no_grad():
            runner.policy.log_std.fill_(log_std)
        metrics = runner._minibatch_step(batch, advantages, rows)
        expected = ACTION_DIM * (per_channel + log_std)
        assert metrics["entropy"] == pytest.approx(expected, rel=1e-5), log_std
        reported.append(metrics["entropy"])

    # The committed initialisation is the first case, and it is the constant a
    # hardwired column would print.
    assert reported[0] == pytest.approx(3.6757543, rel=1e-6)
    assert reported[1] > reported[0]


def test_the_critic_regresses_toward_its_returns(tmp_path: Path) -> None:
    """One value-loss step moves the critic's prediction toward the target.

    Mutation this exists for: a critic that cannot learn -- ``values.detach()``
    inside the value loss, or a frozen value head. Every other trainer test stays
    green while the baseline the advantages are measured against becomes a
    constant, which quietly turns GAE into a Monte-Carlo return estimator.
    """
    runner = _runner(tmp_path, value_coef=0.5, entropy_coef=0.0, learning_rate=1e-2)
    batch = _consistent_batch(runner)
    target = 5.0
    batch["returns"] = torch.full_like(batch["log_probs"], target)
    batch["values"] = torch.zeros_like(batch["log_probs"])
    rows = torch.arange(batch["log_probs"].numel(), device=runner.device)
    advantages = torch.zeros_like(batch["log_probs"])

    before = runner.policy.value(batch["states"])
    metrics = runner._minibatch_step(batch, advantages, rows)
    after = runner.policy.value(batch["states"])
    assert metrics["value_loss"] > 0.0
    error_before = float((target - before).abs().mean())
    error_after = float((target - after).abs().mean())
    assert error_after < error_before, f"{error_before:.4f} -> {error_after:.4f}"


def test_advantages_reach_the_update_normalized(tmp_path: Path) -> None:
    """Advantages are standardized over the valid transitions before any step.

    Mutation this exists for: deleting the normalization line in ``update``, which
    makes the effective step size a function of the reward scale and which no test
    noticed. GAE is stubbed out so the advantages under test are chosen rather
    than inferred -- their mean is 60, nowhere near centred -- and what reaches
    ``_minibatch_step`` must be.
    """
    runner = _runner(tmp_path, n_team=2, epochs=1, minibatches=1)
    buffer = runner.buffer
    device = runner.device
    for _ in range(4):
        buffer.add(
            observations=torch.zeros((2, OBS_DIM), device=device),
            state=torch.zeros(STATE_DIM, device=device),
            actions=torch.zeros((2, ACTION_DIM), device=device),
            log_probs=torch.zeros(2, device=device),
            rewards=torch.zeros(2, device=device),
            value=torch.zeros((), device=device),
            valid=torch.ones(2, dtype=torch.bool, device=device),
            agent_dones=torch.zeros(2, dtype=torch.bool, device=device),
            episode_done=False,
        )
    generator = torch.Generator(device="cpu").manual_seed(31)
    raw = (torch.rand((4, 2), generator=generator) * 20.0 + 50.0).to(device)
    buffer.compute_gae = lambda *args, **kwargs: None
    buffer.advantages[:4] = raw
    buffer.returns[:4] = raw

    log = _record_minibatches(runner)
    runner.update()
    assert log
    normalized = log[0]["advantages"]
    assert normalized.numel() == 8
    assert float(raw.mean()) > 40.0, "the input must not already be centred"
    assert abs(float(normalized.mean())) < 1e-5
    assert abs(float(normalized.std()) - 1.0) < 1e-3
    flat = raw.reshape(-1)
    torch.testing.assert_close(
        normalized.sort().values,
        ((flat - flat.mean()) / flat.std()).sort().values,
        rtol=1e-4,
        atol=1e-4,
    )


def test_every_transition_lands_in_exactly_one_minibatch(tmp_path: Path) -> None:
    """The shuffled index is partitioned into ``minibatches`` groups.

    Mutation this exists for: striding the shuffled index by
    ``count // minibatches`` instead of partitioning it. That orphans a degenerate
    tail whenever the count does not divide -- at the shipped 8 minibatches and
    the Prey count of 7357 measured in experiment 2 it produced nine groups, the
    last holding five rows, so 0.07% of the data carried 11.1% of every averaged
    metric and took a full Adam step on a five-sample gradient. Predators never
    die, 4000 divides by 8, and the bug was invisible in experiments 1 and 3.

    The buffer below is ragged on purpose: slot 2 dies at step 6, so the valid
    count is 30 and 30 % 8 != 0.
    """
    runner = _runner(tmp_path, n_team=3, epochs=1, minibatches=8)
    device = runner.device
    for step in range(12):
        runner.buffer.add(
            observations=torch.zeros((3, OBS_DIM), device=device),
            state=torch.zeros(STATE_DIM, device=device),
            actions=torch.zeros((3, ACTION_DIM), device=device),
            log_probs=torch.zeros(3, device=device),
            rewards=torch.ones(3, device=device),
            value=torch.zeros((), device=device),
            valid=torch.tensor([True, True, step < 6], device=device),
            agent_dones=torch.tensor([False, False, step == 5], device=device),
            episode_done=step == 11,
        )
    count = 12 + 12 + 6
    assert count % runner.ppo.minibatches != 0, "a divisible count tests nothing"

    log = _record_minibatches(runner)
    runner.update()
    groups = [entry["rows"] for entry in log]
    assert len(groups) == runner.ppo.minibatches
    sizes = sorted(int(group.numel()) for group in groups)
    assert min(sizes) > 0, sizes
    assert max(sizes) - min(sizes) <= 1, sizes
    covered = torch.cat(groups).sort().values
    assert torch.equal(covered, torch.arange(count, device=device))


def test_more_minibatches_than_rows_produces_no_empty_group(tmp_path: Path) -> None:
    """A tiny batch degrades to one row per group, never to an empty one.

    An empty minibatch is a ``mean()`` over nothing, i.e. a silent NaN in every
    metric the update reports. The shipped configs never reach it; a smoke config
    with two live transitions and eight minibatches would.
    """
    runner = _runner(tmp_path, n_team=2, epochs=1, minibatches=8)
    device = runner.device
    runner.buffer.add(
        observations=torch.zeros((2, OBS_DIM), device=device),
        state=torch.zeros(STATE_DIM, device=device),
        actions=torch.zeros((2, ACTION_DIM), device=device),
        log_probs=torch.zeros(2, device=device),
        rewards=torch.ones(2, device=device),
        value=torch.zeros((), device=device),
        valid=torch.ones(2, dtype=torch.bool, device=device),
        agent_dones=torch.zeros(2, dtype=torch.bool, device=device),
        episode_done=True,
    )

    log = _record_minibatches(runner)
    metrics = runner.update()
    groups = [entry["rows"] for entry in log]
    assert len(groups) == 2
    assert all(int(group.numel()) == 1 for group in groups)
    assert all(math.isfinite(value) for value in metrics.values())


def _recorded_layout_seeds(config: TrainerConfig) -> list[tuple[bool, int]]:
    """Run a whole schedule with the episodes stubbed out, logging every layout.

    Returns ``(store, layout_seed)`` in call order, so training episodes and each
    evaluation round can be told apart afterwards.
    """
    trainer = MAPPOTrainer(config)
    calls: list[tuple[bool, int]] = []

    def stub(seed: int, store: bool, random_actions: bool = False) -> EpisodeStats:
        """Record the layout seed and skip the episode itself."""
        calls.append((store, seed))
        return EpisodeStats(
            seed=seed,
            returns={team: 0.0 for team in TEAMS},
            starvations={team: 0 for team in TEAMS},
            survivors={team: 0 for team in TEAMS},
            survivor_energy={team: 0.0 for team in TEAMS},
        )

    trainer._run_episode = stub
    trainer.train()
    return calls


def test_train_and_eval_layout_seeds_are_disjoint_over_a_whole_run(
    tmp_path: Path,
) -> None:
    """Held-out layouts stay held out, for the run length the configs ship with.

    The entire paired-evaluation claim in ``RESULTS.md`` rests on this and
    nothing checked it. The seeds come from the real trainer -- only
    ``_run_episode`` is stubbed, so a full 80 iteration schedule plus all three
    evaluation rounds runs in milliseconds -- rather than from re-deriving the
    seed formula here, which would agree with the trainer no matter what it did.
    """
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        for run_seed in (0, 1, 2):
            config = TrainerConfig.load(path)
            config.training.seed = run_seed
            config.training.runs_root = str(tmp_path / f"{path.stem}_seed{run_seed}")
            calls = _recorded_layout_seeds(config)

            label = f"{path.name} seed{run_seed}"
            train_seeds = [layout for store, layout in calls if store]
            eval_seeds = [layout for store, layout in calls if not store]
            expected = (
                config.training.iterations * config.training.episodes_per_iteration
            )
            assert len(train_seeds) == expected, label
            assert eval_seeds, label
            overlap = sorted(set(train_seeds) & set(eval_seeds))
            assert not overlap, f"{label}: {overlap} both trained on and scored on"
            # No training layout is reused either, or the run silently sees fewer
            # distinct arenas than its episode count implies.
            assert len(set(train_seeds)) == len(train_seeds), label

            # Three evaluation rounds in a run: the random baseline, the
            # untrained-policy baseline, then the final score.
            baseline = config.training.baseline_episodes
            assert (
                len(eval_seeds) == 2 * baseline + config.training.eval_episodes
            ), label
            rounds = [
                eval_seeds[:baseline],
                eval_seeds[baseline : 2 * baseline],
                eval_seeds[2 * baseline :],
            ]
            # The SAME layouts in the SAME order every round. That is what makes
            # untrained -> trained a paired comparison rather than two
            # independent samples, and it is what the reported SEM assumes.
            assert rounds[0] == rounds[1] == rounds[2], label
            assert len(rounds[2]) == config.training.eval_episodes, label


def test_the_paired_evaluation_records_survive_to_disk(tmp_path: Path) -> None:
    """``eval.csv`` holds one row per evaluation episode, keyed by layout.

    ``summary.json`` carries only marginal means and SEMs, from which the paired
    per-layout difference cannot be recovered -- so before this file existed the
    headline statistic could not be regenerated from ``runs/`` at all, only
    re-derived by rerunning the experiment. ``report.paired_delta`` reads it.
    """
    from src.algorithms.report import paired_delta

    config = _tiny_config(tmp_path, baseline_episodes=3, eval_episodes=3)
    trainer = MAPPOTrainer(config)
    trainer.train()

    path = trainer.run_dir / "eval.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    phases = ("baseline_uniform_random", "baseline_untrained_policy", "final_eval")
    assert {row["phase"] for row in rows} == set(phases)
    # Deaths by cause are per-episode facts, so they belong beside the per-episode
    # return rather than only in the aggregated summary.
    for team in TEAMS:
        for column in (f"{team}_starvations", f"{team}_survivors"):
            assert column in rows[0], column
            assert all(row[column] != "" for row in rows), column
    for phase in phases:
        layouts = [row["layout_seed"] for row in rows if row["phase"] == phase]
        assert len(layouts) == 3
        assert len(set(layouts)) == 3
    # The untrained and trained phases share their layouts, which is the whole
    # point of writing the seed alongside the return.
    matched = {
        phase: {row["layout_seed"] for row in rows if row["phase"] == phase}
        for phase in phases
    }
    assert matched["baseline_untrained_policy"] == matched["final_eval"]

    mean, sem, count = paired_delta(path, f"{PREDATOR}_return")
    assert count == 3
    assert math.isfinite(mean)
    assert math.isfinite(sem)
