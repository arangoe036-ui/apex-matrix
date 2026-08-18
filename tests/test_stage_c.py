"""Stage C: generation depth, the uniform metabolic scaling, and the biological year.

Three things are pinned here and each of them is a claim a table would otherwise make
without evidence.

* **Generation depth.** ``newborn_survivors`` counts generation 1 surviving and cannot
  distinguish "some babies lived" from "the population reproduced itself". Q1 is the
  second claim, so the arena carries a ``generation`` integer per roster row and the
  tests below constructs a **second-generation birth** and checks it is counted as one.
* **The scaling is uniform.** Every per-simulated-second rate is divided by the same
  factor and nothing else moves, which is exactly the condition under which the
  starvation clock and the episode stretch together. A rate left out is a second
  variable, so the classification of every metabolic field by its unit is asserted to
  be exhaustive rather than trusted.
* **The year terminates at extinction.** Q2 costs almost nothing precisely because
  ``ApexMatrixEnv.step`` rebuilds ``self.agents`` without the dead, so a 4,884 step cap
  measures where the population died rather than running an empty arena to the cap.

Two of these tests are print fences at **delivered** scale. A collision between two
columns of a fixed-width table hid inside a passing test for three reviews here because
the fake counts were one digit narrower than the real ones, so both fences format a row
through the shipped function with the largest values the delivered run can produce.
"""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import c1_population_probe, c1_stage_c, c2_biological_year
from src.algorithms.mappo import (
    EnvConfig,
    MAPPOTrainer,
    PPOConfig,
    TrainerConfig,
    TrainingConfig,
)
from src.envs.core_env import (
    DECISION_HZ,
    PER_EVENT_QUANTITIES,
    PER_SECOND_RATES,
    STEP_COUNTS,
    UNITLESS_FRACTIONS,
    ApexMatrixEnv,
    MetabolismConfig,
    scale_metabolism,
    starvation_time,
)
from src.envs.observation import (
    MAX_ENERGY,
    PREDATOR,
    PREY,
    SEX_FEMALE,
    SEX_MALE,
    IdentityConfig,
    ReproductionConfig,
    build_global_state,
)
from src.envs.rewards import OFFSPRING_REWARD

SEED = 4242
SHIPPED = Path("configs/default.yaml")
# Small enough that two generations fit in a short test episode, and every departure
# from the shipped arm is here rather than scattered through the tests: gestation 5
# instead of 40, no cooldown, and a mating threshold a newborn already clears. These
# make a second generation REACHABLE in a test; they say nothing about how often the
# delivered arms reach one, which is what the C1 run measures.
FAST_BREEDING = ReproductionConfig(
    enabled=True,
    extra_predator_slots=4,
    extra_prey_slots=8,
    gestation_steps=5,
    mating_energy=30.0,
    mating_cooldown=0,
)


def _env(**overrides) -> ApexMatrixEnv:
    """Return the reproduction arena, identity off because the roster is 24 rows."""
    settings = dict(
        num_predators=4,
        num_prey=8,
        num_obstacles=6,
        num_food=14,
        max_cycles=200,
        arena_size=80.0,
        reproduction=FAST_BREEDING,
        identity=IdentityConfig(visible=False),
    )
    settings.update(overrides)
    return ApexMatrixEnv(**settings)


def _rest(env: ApexMatrixEnv) -> dict:
    """Return a zero action for every live agent."""
    return {agent_id: np.zeros(4, dtype=np.float32) for agent_id in env.agents}


def _pair_up(env: ApexMatrixEnv, female: int, male: int) -> None:
    """Put ``male`` on ``female``, both fed and off cooldown, so mating fires."""
    world = env.world
    world.positions[male] = world.positions[female]
    world.energy[[female, male]] = MAX_ENERGY
    world.mating_cooldown[[female, male]] = 0


def _step_fed(env: ApexMatrixEnv, steps: int) -> None:
    """Step ``env``, holding everything fed so the test is not one of the metabolism."""
    for _ in range(steps):
        if not env.agents:
            break
        env.world.energy[env.world.alive] = MAX_ENERGY
        env.step(_rest(env))


# --- The units, enumerated ---------------------------------------------------


# The six rates C1 divides, written out as LITERALS and deliberately not imported.
#
# The self-reference this breaks is the whole point. A trial mutation
# reclassified ``move_drain`` from ``PER_SECOND_RATES`` into ``UNITLESS_FRACTIONS`` and
# **430 tests stayed green**: the partition was still exact and disjoint, the clock
# invariant reads only ``base_drain``, ``rest_regen`` and ``starvation_health_drain``,
# ``health_regen`` was pinned by name -- and the one test that checks which fields moved
# asserted against ``set(PER_SECOND_RATES)``, so **the assertion moved with the
# sabotage**. A C1 arm would then have run full-rate movement drain against half-rate
# base drain: exactly the silent second variable this apparatus exists to prevent.
#
# A test that derives its expectation from the thing under test cannot fail for the
# reason it was written. These six names are the specification, transcribed once, here.
SCALED_RATE_NAMES = frozenset(
    {
        "base_drain",
        "rest_regen",
        "move_drain",
        "sprint_drain",
        "starvation_health_drain",
        "health_regen",
    }
)


def test_every_metabolic_field_is_classified_by_its_unit() -> None:
    """The four unit tuples partition :class:`MetabolismConfig` exactly.

    The enumeration is by name, for a stated reason: *a missed rate is a
    silent second variable.* An arm generated with one per-second rate left unscaled
    differs from its comparator in the scaling AND in whatever that rate controls, and
    no column in any table would say so -- every number would still print.

    This is the structural version of that requirement. A field added to the dataclass
    and not classified fails here, so the failure arrives at the edit rather than in a
    report three hours later.
    """
    classified = (
        PER_SECOND_RATES + PER_EVENT_QUANTITIES + STEP_COUNTS + UNITLESS_FRACTIONS
    )
    declared = {entry.name for entry in fields(MetabolismConfig)}
    assert len(classified) == len(set(classified)), "a field is classified twice"
    assert set(classified) == declared, (
        f"unclassified: {sorted(declared - set(classified))}; "
        f"classified but not a field: {sorted(set(classified) - declared)}"
    )


def test_the_scaled_rates_are_the_six_this_test_names_and_no_others() -> None:
    """``PER_SECOND_RATES`` holds exactly the six names written out in this file.

    **The partition test above cannot catch a rate being reclassified**, because moving
    ``move_drain`` from the rates into the fractions leaves the partition exact and
    disjoint. That was demonstrated once at 430 green tests. So the
    membership is pinned separately, against a literal set, and this is the only
    assertion in the suite that does not derive its expectation from the source it is
    checking.

    It fails in both directions: a rate dropped from the tuple, and a field promoted
    into it that is not a rate.
    """
    assert set(PER_SECOND_RATES) == SCALED_RATE_NAMES, (
        "dropped from the scaled rates: "
        f"{sorted(SCALED_RATE_NAMES - set(PER_SECOND_RATES))}; "
        f"added: {sorted(set(PER_SECOND_RATES) - SCALED_RATE_NAMES)}. A rate that "
        "leaves this tuple stops being divided by the C1 factor and becomes a second "
        "variable inside an arm whose whole claim is that only the clock moved."
    )
    # And every one of the six is really divided, per field and by name rather than by
    # iterating the tuple the scaler itself reads.
    shipped = MetabolismConfig()
    scaled = scale_metabolism(shipped, c1_stage_c.SCALE)
    for name in sorted(SCALED_RATE_NAMES):
        assert getattr(scaled, name) == getattr(shipped, name) / c1_stage_c.SCALE, name
    # Nothing outside the six moved.
    for entry in fields(MetabolismConfig):
        if entry.name not in SCALED_RATE_NAMES:
            assert getattr(scaled, entry.name) == getattr(
                shipped, entry.name
            ), entry.name


def test_health_regen_is_a_per_second_rate_and_the_order_left_it_out() -> None:
    """``health_regen`` is scaled with the drains, and the consequence is stated.

    The Stage C design tabulates five rates to divide and ``health_regen`` is not among
    them, while the rule beside that table asks for every per-second field to be
    enumerated and none missed. It is per second: 3.0 health per simulated second.

    What it costs to miss it is a relation, not a rate. At the shipped values one strike
    takes ``strike_damage / health_regen`` = 65.0 / 3.0 = **21.7 s** to undo against a
    20 s episode, so **a wound outlasts the episode** -- which is what makes escaping
    worth something and a wound never cheap. Left unscaled at 400 steps the same 21.7 s
    sits inside a 40 s episode and a wound becomes recoverable: a change to the
    predation economy, on an arm whose entire claim is that only the clock moved.
    Scaled, it is 43.3 s against 40 s and the relation survives.
    """
    assert "health_regen" in PER_SECOND_RATES
    shipped = MetabolismConfig()
    scaled = scale_metabolism(shipped, c1_stage_c.SCALE)
    assert scaled.health_regen == shipped.health_regen / c1_stage_c.SCALE

    shipped_episode = 200 / DECISION_HZ
    c1_episode = c1_stage_c.EPISODE_STEPS / DECISION_HZ
    assert shipped.strike_damage / shipped.health_regen > shipped_episode
    assert scaled.strike_damage / scaled.health_regen > c1_episode
    # And the counterfactual the classification exists to refuse: leaving it alone
    # inverts the relation, which is the silent second variable in one line.
    unscaled = replace(scaled, health_regen=shipped.health_regen)
    assert unscaled.strike_damage / unscaled.health_regen < c1_episode


def test_uniform_scaling_stretches_the_starvation_clock_by_exactly_the_factor() -> None:
    """``t_starve`` under C1 is ``f`` times ``t_starve`` shipped, from the CONFIGS.

    The invariant that separates uniform scaling from the partial kind. Scaling
    ``base_drain`` alone -- Milestone 4's formula, and the one the earlier Result 1
    table applies -- stretches the starvation clock faster than the episode, so the
    fraction of a biological year an episode covers falls from 4.1% to 2.5%. Uniform
    scaling is exactly clock-neutral and pins it at 4.1%. Both are true of different
    scalings and neither buys biological time.

    Computed from the loaded configs rather than from literals, because a literal agrees
    with a config that was never written. The two figures -- 18.718 s and
    37.436 s -- are checked too, so a change of rates is visible as a changed number
    rather than only as a changed ratio.
    """
    shipped = TrainerConfig.load(SHIPPED).metabolism
    assert starvation_time(shipped) == pytest.approx(18.718, abs=5e-4)

    for arm in c1_stage_c.ARMS:
        made = TrainerConfig.load(c1_stage_c.write_arm(arm)).metabolism
        assert starvation_time(made) == pytest.approx(37.436, abs=5e-4)
        assert starvation_time(made) == pytest.approx(
            c1_stage_c.SCALE * starvation_time(shipped), rel=1e-12
        )
        # The episode stretched by the same factor, which is the other half of it.
        episode = TrainerConfig.load(c1_stage_c.CONFIG_DIR / f"{arm}.yaml").env
        assert episode.max_cycles == c1_stage_c.SCALE * 200
        assert isinstance(episode.max_cycles, int), "a float capacity is not a shape"

    # The partial scaling, for contrast: the clock moves by 3.71x where the episode
    # moves by 2x, so the arm would cover LESS of a year than the shipped one.
    partial = replace(shipped, base_drain=shipped.base_drain / c1_stage_c.SCALE)
    assert starvation_time(partial) > c1_stage_c.SCALE * starvation_time(shipped)


def test_the_generated_c1_arms_are_their_m9_partners_with_the_clock_moved() -> None:
    """Each C1 config is its M9 base with the six rates and ``max_cycles`` changed.

    ``write_override`` asserts this on the whole :class:`TrainerConfig`, every block,
    so this test is the statement that the base is the M9 arm rather than the shipped
    default. It matters because comparability is a claim about a base: C1a is one
    rescaling away from ``m9_stage_a`` and **two** fields away from anything before it.

    The reproduction block is checked separately and by hand, because it is the one
    block C1 inherits wholesale and the one whose single differing field is the entire
    experiment.

    **The expectation is :data:`SCALED_RATE_NAMES`, not ``set(PER_SECOND_RATES)``.**
    It used to be the latter, which made this assertion move with
    any reclassification of a rate: drop ``move_drain`` out of the tuple and both the
    generated config and the set it is checked against lose it together, and the test
    goes on passing while the arm runs full-rate movement drain. A literal is the only
    form of this assertion that can fail for the reason it exists.
    """
    for arm, base_path in c1_stage_c.ARMS.items():
        base = TrainerConfig.load(base_path)
        made = TrainerConfig.load(c1_stage_c.write_arm(arm))
        for block in ("ppo", "traits", "carcass", "identity", "reproduction"):
            assert getattr(made, block) == getattr(base, block), (arm, block)
        differing = {
            entry.name
            for entry in fields(MetabolismConfig)
            if getattr(made.metabolism, entry.name)
            != getattr(base.metabolism, entry.name)
        }
        assert differing == SCALED_RATE_NAMES, (arm, sorted(differing))
        # Per field, by name, and against the base's own value divided by the factor --
        # so a rate that silently stopped being scaled fails here even if it also
        # stopped being listed as one.
        for name in sorted(SCALED_RATE_NAMES):
            assert getattr(made.metabolism, name) == (
                getattr(base.metabolism, name) / c1_stage_c.SCALE
            ), (arm, name)
        assert made.env.max_cycles != base.env.max_cycles
        assert replace(made.env, max_cycles=base.env.max_cycles) == base.env

    a = TrainerConfig.load(c1_stage_c.CONFIG_DIR / "c1a_unpaid.yaml")
    b = TrainerConfig.load(c1_stage_c.CONFIG_DIR / "c1b_paid.yaml")
    apart = [
        entry.name
        for entry in fields(ReproductionConfig)
        if getattr(a.reproduction, entry.name) != getattr(b.reproduction, entry.name)
    ]
    assert apart == ["offspring_credit"], apart
    assert a.identity.visible is False and b.identity.visible is False


def test_the_shipped_config_was_not_touched_by_generating_an_arm() -> None:
    """Generating six configs leaves ``configs/default.yaml`` and the M9 arms unchanged.

    ``configs/default.yaml`` has been unchanged since Milestone 3d (``3b4c46d``,
    2026-08-12) -- sixty commits -- and every figure it anchors depends on that. It was
    added at ``208dcf8`` and changed in three commits after it, all of them before
    Milestone 4; every experiment since has run in generated scratch configs. **The
    earlier version of this docstring said the file had never been modified, which is
    false; the assertion below was always right and is unchanged.** The generator reads
    its bases and writes only under ``runs/``, and this is the assertion rather than the
    intention: a hash before and after, over the shipped file and both M9 arms.
    """
    import hashlib

    watched = [SHIPPED, *c1_stage_c.ARMS.values()]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in watched}
    for arm in c1_stage_c.ARMS:
        written = c1_stage_c.write_arm(arm)
        assert written.parts[0] == "runs", written
    after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in watched}
    assert before == after


# --- Generation depth --------------------------------------------------------


def test_the_c1_control_cross_check_catches_a_control_that_moved() -> None:
    """The two arms' controls must agree behaviourally and differ by exactly the payout.

    The Milestone 9 check in its C1 form, and the reason it is a test rather than a
    reading is the Milestone 7 near-miss: that version of this guard **printed**
    in one direction where it should have raised, and its own output read "0 of 15
    columns differ" inside a sentence saying they must.

    Both directions are exercised on constructed summaries, because a green real run
    exercises neither: a check that has never been shown to fire is a check nobody knows
    the polarity of.
    """
    roster = {"num_predators": 4, "num_prey": 8}
    slots = {"extra_predator_slots": 4, "extra_prey_slots": 8}
    control = {column: 1.0 for column in c1_stage_c.BEHAVIOURAL}
    control["predator_births"] = 2.0
    control["prey_births"] = 3.0
    paid = dict(control)
    for team, size in ((PREDATOR, 8), (PREY, 16)):
        control[f"{team}_return"] = 0.0
        paid[f"{team}_return"] = (
            OFFSPRING_REWARD * 2.0 * control[f"{team}_births"] / size
        )
    run = {
        "config": {"env": roster, "reproduction": slots},
        "baseline_uniform_random": control,
    }
    arms = list(c1_stage_c.ARMS)
    data = {
        arms[0]: {seed: run for seed in c1_stage_c.SEEDS},
        arms[1]: {
            seed: {"config": run["config"], "baseline_uniform_random": paid}
            for seed in c1_stage_c.SEEDS
        },
    }
    assert c1_stage_c.check_the_controls_are_one_reward_apart(data) > 0

    # A behavioural column that moved: the reward reached something it cannot reach.
    moved = dict(paid)
    moved["grazes"] = 2.0
    data[arms[1]] = {
        seed: {"config": run["config"], "baseline_uniform_random": moved}
        for seed in c1_stage_c.SEEDS
    }
    with pytest.raises(AssertionError, match="grazes"):
        c1_stage_c.check_the_controls_are_one_reward_apart(data)

    # A return that moved by the wrong amount -- paid to one parent instead of two, say.
    halved = dict(paid)
    halved[f"{PREY}_return"] = paid[f"{PREY}_return"] / 2.0
    data[arms[1]] = {
        seed: {"config": run["config"], "baseline_uniform_random": halved}
        for seed in c1_stage_c.SEEDS
    }
    with pytest.raises(AssertionError, match="credited births predict"):
        c1_stage_c.check_the_controls_are_one_reward_apart(data)

    # And a control that produced no births at all, where the payout arithmetic is
    # satisfied by zero on both sides and only the strict inequality can catch it: the
    # treatment never reached the arena and C1b is C1a.
    barren = {column: 1.0 for column in c1_stage_c.BEHAVIOURAL}
    barren["predator_births"] = barren["prey_births"] = 0.0
    for team in (PREDATOR, PREY):
        barren[f"{team}_return"] = 0.0
    data = {
        arm: {
            seed: {"config": run["config"], "baseline_uniform_random": dict(barren)}
            for seed in c1_stage_c.SEEDS
        }
        for arm in arms
    }
    with pytest.raises(AssertionError, match="did not move"):
        c1_stage_c.check_the_controls_are_one_reward_apart(data)


def test_the_initial_roster_is_generation_zero() -> None:
    """Every row starts at depth 0, live and dormant alike.

    A dormant row is 0 because it holds no agent yet, and that is what makes the maximum
    over the whole array the deepest generation the episode reached without needing a
    sentinel to be filtered out first.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    assert world.generation.shape == world.alive.shape
    assert world.generation.dtype == np.int32
    assert not world.generation.any()


def test_a_child_takes_the_deeper_parents_generation_plus_one() -> None:
    """The sire's depth counts, not only the mother's.

    A father is a parent. A generation-0 female carrying a generation-1 male's child has
    produced a **second**-generation birth, and a matrilineal count would report it as
    another first-generation one -- which would understate exactly the quantity Q1 is
    about. The sire's depth is planted before conception here so the child's is decided
    by his and by nothing else.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    rows = world.team_rows(PREY)
    female = int(rows[world.sex[rows] == SEX_FEMALE][0])
    male = int(rows[world.sex[rows] == SEX_MALE][0])
    world.generation[male] = 5
    _pair_up(environment, female, male)

    _step_fed(environment, FAST_BREEDING.gestation_steps + 3)
    counters = environment.reproduction_counters
    assert counters.births >= 1, counters
    born = np.flatnonzero(world.alive & ~world.spawned)
    assert born.size >= 1
    assert int(world.generation[int(born[0])]) == 6
    assert (
        counters.births_by_generation[PREY].get(6, 0) >= 1
    ), counters.births_by_generation


def test_a_second_generation_birth_is_counted_as_one() -> None:
    """An agent born during the episode becomes a parent, and the count says depth 2.

    **This is the measurement Stage C's Q1 exists to make**, and the reason
    ``newborn_survivors`` could not make it: that column is generation 1 surviving and
    reads identically whether the population replaced itself or merely produced a few
    babies that lived. A depth-2 birth is the difference, so it is constructed here
    rather than waited for.

    The newborn's sex is written directly, because it is drawn at birth and a test that
    depends on the draw is a test of the RNG. Everything else is the arena's own path:
    the newborn is moved next to an adult of the opposite sex and the mating predicate
    does the rest.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    rows = world.team_rows(PREY)
    female = int(rows[world.sex[rows] == SEX_FEMALE][0])
    male = int(rows[world.sex[rows] == SEX_MALE][0])
    _pair_up(environment, female, male)
    _step_fed(environment, FAST_BREEDING.gestation_steps + 3)

    born = np.flatnonzero(world.alive & ~world.spawned)
    assert born.size >= 1, "the first generation never arrived"
    child = int(born[0])
    assert int(world.generation[child]) == 1

    # The newborn is now a parent-to-be. A second adult male, so the pairing does not
    # depend on which sex the first birth happened to produce.
    world.sex[child] = SEX_FEMALE
    partner = int(rows[world.sex[rows] == SEX_MALE][-1])
    world.generation[partner] = 0
    _pair_up(environment, child, partner)
    _step_fed(environment, FAST_BREEDING.gestation_steps + 3)

    counters = environment.reproduction_counters
    histogram = counters.births_by_generation[PREY]
    assert histogram.get(2, 0) >= 1, histogram
    assert int(world.generation.max()) >= 2
    # And the histogram is a partition of the births rather than a second tally of them.
    total = sum(
        sum(counts.values()) for counts in counters.births_by_generation.values()
    )
    assert total == counters.births, (counters.births_by_generation, counters.births)


def test_the_trainer_reports_generation_depth_over_a_whole_episode() -> None:
    """A rollout carries ``births_by_generation`` and ``max_generation`` per team.

    The end-to-end path, because every intermediate one has been correct in this project
    while the number that reached ``summary.json`` was not. Uniform-random actions and
    the trainer's own seeded generator, so a fresh trainer reproduces this episode
    exactly -- the same reason ``test_the_generations_metric_counts_the_born_and_not_
    the_spawned`` uses them.

    The assertion is ``>= 2`` rather than the depth this arena happens to reach, because
    the claim is that a second generation is representable and counted, not that this
    layout produces three of them.
    """
    config = TrainerConfig(
        env=EnvConfig(max_cycles=400, arena_size=80.0),
        ppo=PPOConfig(hidden_dim=32, epochs=1, minibatches=2),
        training=TrainingConfig(
            iterations=1,
            episodes_per_iteration=1,
            baseline_episodes=1,
            eval_episodes=1,
            runs_root="runs_tmp_stage_c",
        ),
        identity=IdentityConfig(visible=False),
        reproduction=FAST_BREEDING,
    )
    trainer = MAPPOTrainer(config, device=torch.device("cpu"))
    stats = trainer._run_episode(seed=10, store=False, random_actions=True)

    for team in (PREDATOR, PREY):
        histogram = stats.births_by_generation[team]
        assert sum(histogram.values()) == stats.births[team], (team, histogram)
        assert all(depth >= 1 for depth in histogram), (team, histogram)
        assert stats.max_generation[team] >= max(histogram, default=0), team
    assert max(stats.max_generation.values()) >= 2, stats.births_by_generation
    # The headline scalar the CSV columns carry, derived the same way the trainer does.
    second = sum(
        count
        for team in (PREDATOR, PREY)
        for depth, count in stats.births_by_generation[team].items()
        if depth >= 2
    )
    assert second >= 1


# --- The biological year -----------------------------------------------------


def test_a_dead_mothers_gestation_keeps_ticking_and_nothing_in_the_arena_reads_it() -> (
    None
):
    """``_advance_timers`` does not gate gestation on ``alive``, and that is invisible.

    Found while building the ecosystem probe, which read the raw array and reported
    gestations "completed" at 215% of their own length. The cause is one line:
    ``world.gestation += world.pregnant`` runs over the whole roster, and death clears
    neither flag, so a mother who dies while carrying accumulates gestation for the rest
    of the episode.

    **It is recorded rather than fixed**, and the two halves of this test are why.
    Everything that consumes gestation already gates on liveness -- ``_resolve_births``
    requires ``alive & pregnant``, and ``build_global_state`` zeroes the sex and
    gestation columns of a dead row so a corpse does not report a pregnancy it cannot
    deliver -- so the runaway counter reaches no observation, no critic and no birth.
    Changing the arena to fix an invisible artifact would retire nothing and risk the
    bit-identity the reproduction tests pin. What it does reach is any tool that reads
    ``world.gestation`` directly, which is why the probe masks it and why this test
    states the property instead of leaving it for the next reader to rediscover.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    rows = world.team_rows(PREY)
    female = int(rows[world.sex[rows] == SEX_FEMALE][0])
    male = int(rows[world.sex[rows] == SEX_MALE][0])
    _pair_up(environment, female, male)
    _step_fed(environment, 2)
    assert bool(world.pregnant[female]), "she never conceived"

    world.alive[female] = False
    carried = int(world.gestation[female])
    _step_fed(environment, 10)

    # Half one: the counter really does run on past the configured length, unbounded.
    assert int(world.gestation[female]) == carried + 10
    assert int(world.gestation[female]) > FAST_BREEDING.gestation_steps
    assert bool(world.pregnant[female])
    # Half two: and no consumer can see it. The critic's row for a dead agent carries
    # zero in both reproduction columns, which is what makes the artifact harmless.
    state = build_global_state(world)
    block = state[: 9 * len(world.agent_ids)].reshape(len(world.agent_ids), 9)
    assert block[female, 7] == 0.0, "a corpse reported its sex"
    assert block[female, 8] == 0.0, "a corpse reported a pregnancy"
    # And she delivers nothing, however long the counter runs.
    before = environment.reproduction_counters.births
    _step_fed(environment, 5)
    assert environment.reproduction_counters.births == before


def test_a_year_long_arena_terminates_at_extinction_rather_than_the_cap() -> None:
    """``max_cycles`` 4,884 is accepted and the episode ends when the last agent dies.

    This is what makes Q2 nearly free, and it is a property of ``step`` rather than of
    any new code: ``self.agents`` is rebuilt each step without the terminated and the
    truncated, so ``while env.agents:`` exits at extinction. The cap only stops the
    episode being cut short of a year.

    Reproduction is OFF here and the agents are not fed, so nothing can replace the
    population and the run is a pure starvation clock: the arena must empty at roughly
    ``t_starve``, which at the shipped rates is 187 decision steps for an agent that
    rests. The assertion is on the ORDER of magnitude against the 4,884 cap, because
    an episode that ran to the cap with an empty arena is what this test exists to
    catch, and it would be off by a factor of twenty rather than by rounding.
    """
    cap = c2_biological_year.year_steps("wolf")
    assert cap == 4884
    environment = ApexMatrixEnv(
        num_predators=4,
        num_prey=8,
        num_obstacles=6,
        num_food=0,
        max_cycles=cap,
        arena_size=80.0,
    )
    environment.reset(seed=SEED)
    steps = 0
    while environment.agents:
        environment.step(_rest(environment))
        steps += 1
    environment.close()

    resting = starvation_time(MetabolismConfig()) * DECISION_HZ
    assert steps < cap, "the arena ran to the cap with nothing alive in it"
    assert steps == pytest.approx(resting, rel=0.05), (steps, resting)


def _halved_run(tmp_path: Path) -> tuple[Path, MetabolismConfig]:
    """Write a run whose recorded metabolism DIFFERS from the shipped one.

    The difference is what makes the two tests below able to fail. Against a run whose
    block already matches ``configs/default.yaml``, resolving it and imposing the
    shipped one are the same thing, and either test would pass whichever line the source
    held -- which is exactly how an uncovered resolve line survives unnoticed.
    """
    run = tmp_path / "fake_arm" / "seed0"
    run.mkdir(parents=True)
    halved = scale_metabolism(TrainerConfig.load(SHIPPED).metabolism, 2.0)
    assert halved != TrainerConfig.load(SHIPPED).metabolism
    (run / "summary.json").write_text(
        json.dumps(
            {
                "config": {
                    "env": {
                        "num_predators": 4,
                        "num_prey": 8,
                        "num_obstacles": 6,
                        "num_food": 14,
                        "max_cycles": 400,
                        "arena_size": 80.0,
                    },
                    "metabolism": {
                        entry.name: getattr(halved, entry.name)
                        for entry in fields(MetabolismConfig)
                    },
                    "identity": {"visible": False},
                    "reproduction": {
                        entry.name: getattr(FAST_BREEDING, entry.name)
                        for entry in fields(ReproductionConfig)
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    return run, halved


def test_the_population_probe_replays_each_arm_in_its_own_arena(
    tmp_path: Path,
) -> None:
    """``build_own_env`` resolves the run's metabolism and its own episode length.

    The opposite rule to the year replay's, and both are load-bearing for different
    questions. C1 asks what this ecosystem does, so its population trajectory has to be
    measured in the ecosystem it trained in -- a C1 policy stepped through the shipped
    rates would produce a trajectory of the wrong world. Imposing the shipped block here
    would leave every column printable and every number wrong.
    """
    run, halved = _halved_run(tmp_path)
    environment = c1_population_probe.build_own_env(str(run))
    assert environment.metabolism == halved
    assert environment.metabolism != TrainerConfig.load(SHIPPED).metabolism
    assert environment.max_cycles == 400
    assert environment.reproduction == FAST_BREEDING
    environment.close()


def test_the_year_replay_runs_every_arm_at_the_shipped_metabolism(
    tmp_path: Path,
) -> None:
    """``build_year_env`` imposes ``configs/default.yaml``'s rates, not the run's own.

    **Milestone 7's worst defect, in its Stage C form.** That one replaced one
    resolved config block with a default, left 307 tests green, and published a headline
    measured under the wrong reward rule. The same line here would replay the C1 arms
    against a year twice as long as the one being reported, and every number would still
    print.

    The run carries a metabolism that differs from the shipped one, which is the only
    way this can fail -- see :func:`_halved_run`.
    """
    run, halved = _halved_run(tmp_path)
    shipped = TrainerConfig.load(SHIPPED)
    environment = c2_biological_year.build_year_env(str(run), 4884)
    assert environment.metabolism == shipped.metabolism
    assert environment.metabolism != halved
    # And the rest of the arena IS the run's own, which is the other half of the rule.
    assert environment.reproduction == FAST_BREEDING
    assert environment.max_cycles == 4884
    environment.close()


# --- Print fences, at delivered scale ----------------------------------------


def _widest_c1_phase() -> dict:
    """Return a phase dict at the widest values a delivered C1 arm can produce.

    Not toy numbers. A C1 episode is 400 steps over a 24 row roster, so live agent-steps
    reach 9,600 an episode and ``summary.json`` sums 30 of them: six digits. Population
    counts run to the 24 row roster, and the depth to the 8 dormant Prey slots.
    A fence built from one-digit counts is how a collision hides.
    """
    steps = 400 * 24 * 30
    return {
        "episodes": 30.0,
        "predator_live_agent_steps": float(steps),
        "prey_live_agent_steps": float(steps),
        "predator_births": 8.0,
        "prey_births": 16.0,
        "failed_births": 12.0,
        "predator_second_generation_births": 4.0,
        "prey_second_generation_births": 8.0,
        "predator_max_generation": 8.0,
        "prey_max_generation": 8.0,
        "predator_newborn_survivors": 4.0,
        "prey_newborn_survivors": 8.0,
        "predator_survivors": 8.0,
        "prey_survivors": 16.0,
        "predator_starvations": 8.0,
        "prey_starvations": 16.0,
        "captures": 128.0,
        "grazes": 512.0,
    }


def test_the_c1_table_survives_a_delivered_scale_row() -> None:
    """Every C1 column holds its width at the largest values the arm can produce.

    A print collision -- two numbers running together with no space between them --
    survived three reviews in this repository inside a passing test, because the test's
    fake counts were one digit narrower than the delivered ones. So this formats a row
    through the shipped function at delivered scale and checks two things a narrow row
    cannot: that the line is exactly as wide as its header, and that it splits into
    the same number of fields.
    """
    line = c1_stage_c.format_row("c1b_paid", 2, "train", _widest_c1_phase(), start=12)
    assert len(line) == len(c1_stage_c.HEADER), (
        f"row is {len(line)} wide against a {len(c1_stage_c.HEADER)} wide header:"
        f"\n{c1_stage_c.HEADER}\n{line}"
    )
    assert len(line.split()) == len(
        c1_stage_c.HEADER.split()
    ), f"two columns collided:\n{c1_stage_c.HEADER}\n{line}"


def test_the_year_table_survives_a_delivered_scale_row() -> None:
    """Every C2 column holds its width at a full year and a four-digit kill count.

    The delivered maxima here are a median at the 4,884 step cap -- the case where the
    population survives the whole year, which is the one outcome the table exists to be
    able to report -- and a kill count large enough to meet the ~260 a predator team
    would need to eat for one.
    """
    cap = 4884
    tally = {
        "steps_median": float(cap),
        "steps_min": cap,
        "steps_max": cap,
        "starvation_times_median": c2_biological_year.in_starvation_times(cap),
        "days_wolf": 365.25,
        "days_hare": 365.25,
        "kills_per_episode": 260.0,
        "prey_ever_per_episode": 1024.0,
        "max_generation": 8,
        "layouts_reaching_the_year": 30,
        # The widest milestone tag any arm carries, so the incomparability column is
        # fenced at delivered width like every other. It is a column rather than a
        # comment because this table prints M9 and C1 rows adjacent.
        "trained_under": max(
            (milestone for _, milestone in c2_biological_year.ARMS), key=len
        ),
    }
    line = c2_biological_year.format_row("m9_stage_b", 2, "C2", tally, cap)
    assert len(line) == len(c2_biological_year.HEADER), (
        f"row is {len(line)} wide against a {len(c2_biological_year.HEADER)} wide "
        f"header:\n{c2_biological_year.HEADER}\n{line}"
    )
    assert len(line.split()) == len(
        c2_biological_year.HEADER.split()
    ), f"two columns collided:\n{c2_biological_year.HEADER}\n{line}"

    # --- The incomparability column, pinned against LITERALS ------------------
    #
    # This is the fourth appearance of the self-referential fence in this project.
    # Everything above compares the row against ``HEADER`` --
    # the same module constant the formatter reads -- so deleting ``trained_at`` from
    # both at once left the whole suite green and **re-armed the exact defect the
    # column was added to fix**: the milestone tag would reach the JSON only again,
    # while the printed table put an M9 row next to a C1 row with nothing saying they
    # were trained in different arenas.
    #
    # A literal name and a literal field position are the only form of this that can
    # fail for the reason it exists.
    assert "trained_at" in c2_biological_year.HEADER, (
        "the C2 table has no 'trained_at' column. It is not decoration: this table "
        "prints M9 and C1 rows adjacent, they were trained in different arenas, and "
        "the standing rule is that the incomparability appears wherever the table does."
    )
    assert c2_biological_year.HEADER.split()[3] == "trained_at", (
        f"'trained_at' moved out of field 4 of the header: "
        f"{c2_biological_year.HEADER.split()}"
    )
    tagged = c2_biological_year.format_row(
        "m9_stage_b", 2, "C2", {**tally, "trained_under": "M9_200step"}, cap
    )
    assert tagged.split()[3] == "M9_200step", (
        f"field 4 of a formatted row is {tagged.split()[3]!r}, not the milestone tag "
        f"it was given:\n{c2_biological_year.HEADER}\n{tagged}"
    )
    # And every tag really is a single token, or the field positions above shift and
    # the delivered-scale fence silently counts one column too many.
    for _, milestone in c2_biological_year.ARMS:
        assert len(milestone.split()) == 1, milestone


def test_every_arm_is_labelled_with_the_milestone_that_trained_it() -> None:
    """Each arm's own tag reaches its own row, and the tags say the right thing.

    **The fifth appearance of this family, one link up the chain.**
    The fence above tests ``format_row`` in isolation. It therefore proves the column
    exists and holds its width, and can say nothing at all about whether the value in
    it is the right one. Replacing ``row()``'s ``"trained_under": milestone`` with the
    constant ``"M9_200step"`` left all 431 tests green while every printed row --
    the six C1 rows included -- claimed Milestone 9 training. That is the same defect in
    **content** rather than in existence, and it re-arms the same misreading the
    column was added to prevent.

    Two assertions, and the second is the one that does not move with the source:

    * the mapping round-trips: ``row()`` puts each arm's tag into that arm's own line;
    * and the tags are correct by the rule they encode -- an arm trained under
      Milestone 9 carries the M9 tag, a Stage C arm carries the C1 tag. That is
      checked against literal prefixes rather than against :data:`ARMS`, so a
      mislabelled entry in the table itself fails here instead of being copied into
      the expectation.
    """
    tally = {
        "steps_median": 300.0,
        "steps_min": 200,
        "steps_max": 400,
        "starvation_times_median": 1.6,
        "days_wolf": 22.4,
        "days_hare": 6.4,
        "kills_per_episode": 2.0,
        "prey_ever_per_episode": 8.5,
        "max_generation": 1,
        "layouts_reaching_the_year": 0,
    }
    seen = {}
    for arm, milestone in c2_biological_year.ARMS:
        line = c2_biological_year.row(arm, 0, "C2", [_year_record()], 4884, milestone)
        assert line["trained_under"] == milestone, arm
        assert (
            c2_biological_year.format_row(
                arm, 0, "C2", {**tally, **line}, 4884
            ).split()[3]
            == milestone
        ), arm
        seen[arm] = line["trained_under"]

    # The rule the tag encodes, against literals. A Milestone 9 arm trained over 200
    # step episodes at the shipped metabolism; a Stage C arm over 400 at half. Mislabel
    # one entry in ARMS and the table asserts the wrong provenance for six rows.
    for arm, milestone in seen.items():
        expected = "M9_200step" if arm.startswith("m9_") else "C1_400step"
        assert milestone == expected, (
            f"{arm} is tagged {milestone!r}; an arm whose name begins {arm[:3]!r} was "
            f"trained under {expected}. The tag is the only thing in the printed table "
            "that says an M9 row and a C1 row did not come from the same arena."
        )
    assert len(seen) == 4 and len(set(seen.values())) == 2


def test_the_year_replay_reads_each_arms_own_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every arm-seed row is built from that arm-seed's own run directory.

    **The link above the one the test before it covers, found by looking rather than
    by being told.** ``main`` builds each run path from the arm name; point every arm
    at one checkpoint and all twenty-four rows describe a single policy under twelve
    different labels, with correct per-arm tags printed beside them. Every assertion
    in this file passed under that sabotage before this test existed.

    **The C3 control cross-check cannot catch it, and it is worth saying why.** That
    guard asserts the twelve uniform-random controls are *identical*; replaying one
    checkpoint everywhere makes them more identical, not less. A guard that a defect
    satisfies harder than the correct code does is no guard against that defect.

    ``replay`` is monkeypatched to record its arguments and return a synthetic episode,
    so this is a wiring test and runs in milliseconds without touching a checkpoint. The
    metabolism guard is stubbed for the same reason -- it is pinned by its own test.
    """
    seen: list[str] = []

    def _fake_replay(run: str, cap: int, layouts: int, random_actions: bool) -> list:
        seen.append(run)
        return [_year_record()]

    monkeypatch.setattr(c2_biological_year, "replay", _fake_replay)
    monkeypatch.setattr(
        c2_biological_year,
        "check_the_shipped_metabolism_is_the_m9_arms_own",
        lambda arms: None,
    )
    out = tmp_path / "tallies.json"
    assert c2_biological_year.main(["--layouts", "1", "--out", str(out)]) == 0

    # Two policies (C2 and C3) per arm-seed, so each run directory is visited twice.
    wanted = [
        str(c2_biological_year.RUNS / arm / f"seed{seed}")
        for arm, _ in c2_biological_year.ARMS
        for seed in c2_biological_year.SEEDS
        for _ in range(2)
    ]
    assert seen == wanted, (
        "the year replay did not read each arm-seed's own checkpoint:\n"
        f"  visited {sorted(set(seen))}\n  expected {sorted(set(wanted))}"
    )
    assert len(set(seen)) == 12, sorted(set(seen))
    # And the written artifact carries the arm each row came from, so the JSON is not
    # twelve copies of one measurement under twelve names either.
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert {entry["arm"] for entry in payload["arms"]} == {
        arm for arm, _ in c2_biological_year.ARMS
    }


def _year_record() -> dict:
    """One synthetic C2 episode record, the shape :func:`replay` returns."""
    return {
        "layout": 900000,
        "steps": 300,
        "captures": 2,
        "births": {PREDATOR: 0, PREY: 1},
        "prey_ever": 9,
        "predator_ever": 4,
        "extinct_at": {PREDATOR: 300, PREY: None},
        "survivors": {PREDATOR: 0, PREY: 1},
        "max_generation": {PREDATOR: 0, PREY: 1},
        "reached_year": False,
    }


def test_the_ecosystem_table_survives_a_delivered_scale_row() -> None:
    """Every ecosystem column holds its width at a full roster and a full episode.

    The widest cells here are the live agent-steps -- 400 steps over 16 Prey rows across
    30 layouts, so six digits -- and the death counts they divide, which at the roster's
    own cap are two-digit per episode and three-digit pooled.
    """
    steps = 400 * 16 * 30
    tally = {
        "live_agent_steps": {PREDATOR: steps, PREY: steps},
        "population": {
            team: {"start": 8.0, "q1": 16.0, "median": 16.0, "q3": 16.0, "end": 16.0}
            for team in (PREDATOR, PREY)
        },
        "deaths": {
            team: {"starved": 480, "predated": 480} for team in (PREDATOR, PREY)
        },
        "newborn_deaths": {PREDATOR: 120, PREY: 240},
        "newborn_never_fed": {PREDATOR: 120, PREY: 240},
        "female_live_steps": steps,
        "pregnant_steps": steps,
        "gestation_completed_mean": 1.0,
    }
    for line in c1_population_probe.format_rows("c1b_paid", 2, "train", tally):
        assert len(line) == len(c1_population_probe.HEADER), (
            f"row is {len(line)} wide against a "
            f"{len(c1_population_probe.HEADER)} wide header:"
            f"\n{c1_population_probe.HEADER}\n{line}"
        )
        assert len(line.split()) == len(
            c1_population_probe.HEADER.split()
        ), f"two columns collided:\n{c1_population_probe.HEADER}\n{line}"
