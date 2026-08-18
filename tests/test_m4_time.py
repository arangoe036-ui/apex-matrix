"""Guards for Milestone 4's episode-length arms, and for the arithmetic under them.

Milestone 4 tests whether coordination needs *time*, and the whole design rests on
one calculation: that lengthening an episode while rescaling ``base_drain`` leaves
the Predator's energy task where it was. That calculation was wrong twice before it
was right -- once by scaling ``base_drain`` proportionally instead of solving for a
constant requirement, once by forgetting that the starting 100 energy is a fixed
offset that does not scale -- so none of it is taken on trust here.

Four things are checked, and the second is the one that matters:

* the arms as **declared** hold the requirement constant (arithmetic, from the
  generated configs rather than from the design's own numbers);
* the **arena** charges exactly that requirement, measured by driving a Predator
  through real steps rather than by re-deriving the formula the source already has;
* the ceiling and the control arm are what the design calls for: 633 steps is the last
  legal length, and ``naive400`` demands more than the whole per-capita Prey supply;
* the two idling columns are measured at the two thresholds they claim to be, and
  the premise table's four constants are the report's own rather than copies of them.

The last one is a correction. Every constant the report prints its premise table
from was re-declared here as a literal, so setting any of them wrong in
``scripts/m4_time_report.py`` printed a false premise and a false ceiling with the
whole suite green; and ``pred stalled frac`` was read as evidence about the metabolic
idling loophole while being measured five times looser than the branch that loophole
lives in.

Nothing here reads ``runs/``, which is gitignored: these must pass on a clean clone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.m3d_cost_sweep import (
    BASE_CONFIG,
    ITERATIONS,
    PARAMETERS,
    write_override,
)

# The premise table's constants, imported from the module that prints them. They
# were literals in both places, which is what let a wrong one print a false table
# with a green suite; see the docstring above.
from scripts.m4_time_report import (
    CEILING_STEPS,
    DEFAULT_NEED,
    DEFAULT_TRAIN_STEPS,
    REALIZED_KILL_ENERGY,
)
from scripts.tuning_report import behaviour, probe_counts
from scripts.viewer_behaviour_probe import Probe, observe
from src.algorithms.mappo import TrainerConfig
from src.envs.core_env import (
    DT,
    FRAME_SKIP,
    MAX_ENERGY,
    MOVING_SPEED_EPS,
    ApexMatrixEnv,
    MetabolismConfig,
)
from src.envs.observation import PREDATOR

TIME = PARAMETERS["time"]
# Simulated seconds per decision step: 3 physics ticks at 30 Hz, i.e. 10 Hz decisions.
STEP_SECONDS = FRAME_SKIP * DT
# The tolerances stay local because they are properties of this suite rather than
# of the report: ``NEED_TOLERANCE`` is the third decimal place the ``base_drain``
# values were rounded to, i.e. 0.02 energy or 0.02% of ``DEFAULT_NEED``, and
# ``BUDGET_TOLERANCE`` is the fraction of ``DEFAULT_TRAIN_STEPS`` the worst integer
# episode count lands away from the reference.
NEED_TOLERANCE = 0.05
BUDGET_TOLERANCE = 0.20


def arms(config_dir: Path) -> list[tuple[tuple[float, ...], str, TrainerConfig]]:
    """Return every arm as (level values, tag, loaded config).

    Loaded through ``write_override`` and ``TrainerConfig.load`` rather than from the
    registry's numbers directly, so what is tested is the file the trainer would
    actually read -- including ``__post_init__``, which is the guard.
    """
    built = []
    for values in TIME.levels:
        path = config_dir / f"{TIME.tag(values)}.yaml"
        config = TrainerConfig.load(write_override(TIME.fields_moved, values, path))
        built.append((values, TIME.tag(values), config))
    return built


def moving_need(config: TrainerConfig) -> float:
    """Return the energy a Predator that moves throughout must eat in one episode.

    ``(base_drain + move_drain) x seconds - MAX_ENERGY``. The starting stock is a
    fixed offset and does not scale with the episode: that is the term dropped on the
    first attempt at this derivation, and dropping it turns a constant task into one
    that grows with length.
    """
    seconds = config.env.max_cycles * STEP_SECONDS
    rate = config.metabolism.base_drain + config.metabolism.move_drain
    return rate * seconds - MAX_ENERGY


def resting_need(config: TrainerConfig) -> float:
    """Return the same requirement for a Predator that never moves at all."""
    seconds = config.env.max_cycles * STEP_SECONDS
    rate = config.metabolism.base_drain - config.metabolism.rest_regen
    return rate * seconds - MAX_ENERGY


def solved_drain(steps: int) -> float:
    """Return the ``base_drain`` that holds the moving requirement at its default."""
    seconds = steps * STEP_SECONDS
    return (DEFAULT_NEED + MAX_ENERGY) / seconds - MetabolismConfig().move_drain


def test_the_energy_task_is_held_constant_across_the_lengthened_arms(
    tmp_path: Path,
) -> None:
    """Every arm on the axis must demand the default's 90 energy, not more.

    The failure this exists for: a lengthened arm whose ``base_drain`` was scaled the
    obvious way instead of solved for, which makes the arm a starvation study wearing
    an episode-length label. Read off the generated config's own numbers, so editing a
    level without redoing the arithmetic fails here.
    """
    for values, tag, config in arms(tmp_path):
        if not TIME.on_axis(values):
            continue
        assert moving_need(config) == pytest.approx(DEFAULT_NEED, abs=NEED_TOLERANCE), (
            f"{tag} demands {moving_need(config):.3f} energy of a moving Predator "
            f"against the default's {DEFAULT_NEED}, so it is not energy-matched"
        )
        assert config.metabolism.base_drain == pytest.approx(
            solved_drain(config.env.max_cycles), abs=0.001
        )


def test_the_naive_control_arm_demands_more_kills_than_prey_exist(
    tmp_path: Path,
) -> None:
    """``naive400`` is the control on that same arithmetic and must be brutal.

    It is 400 steps at the unrescaled default ``base_drain``, which is the trap the
    energy-matched arms exist to avoid: the requirement rises to 280 energy, i.e. 4.00
    kills at the nominal ``capture_energy`` and 5.03 against the 55.7 a kill is
    measured to bank, against a per-capita Prey supply of exactly 2. If this arm does
    not starve, the arithmetic every other arm was solved from is wrong.
    """
    for values, tag, config in arms(tmp_path):
        supply = config.env.num_prey / config.env.num_predators
        kills = moving_need(config) / config.metabolism.capture_energy
        if TIME.on_axis(values):
            assert kills < supply, f"{tag} is past the Prey supply and should not be"
        else:
            assert moving_need(config) == pytest.approx(280.0, abs=NEED_TOLERANCE)
            assert kills >= 2.0 * supply, (
                f"{tag} demands {kills:.2f} kills against a supply of {supply}, which "
                "is not the impossible task it is supposed to be"
            )


def test_the_arena_charges_every_arm_the_energy_it_was_solved_from(
    tmp_path: Path,
) -> None:
    """Drive a Predator through real steps and compare the drain against the solution.

    This is the check that does not re-derive the formula the source already has: it
    steps the arena with a fixed full-thrust action and measures what leaves the energy
    column. It also pins the two premises that were wrong before they were right
    -- that a Predator starts on exactly ``MAX_ENERGY``, and that one decision step is
    ``FRAME_SKIP * DT`` simulated seconds rather than one.

    Samples are taken only where the agent is genuinely moving: a Predator clamped
    against a wall has a commanded speed under ``MOVING_SPEED_EPS`` and is charged the
    resting rate, which is a real property of the arena and not an error to average
    over.
    """
    for _, tag, config in arms(tmp_path):
        env = ApexMatrixEnv(
            num_predators=config.env.num_predators,
            num_prey=config.env.num_prey,
            num_obstacles=config.env.num_obstacles,
            # No food, so nothing can credit energy back and confuse a drain with a
            # meal. The trigger channel is held below threshold for the same reason.
            num_food=0,
            max_cycles=config.env.max_cycles,
            arena_size=config.env.arena_size,
            metabolism=config.metabolism,
        )
        env.reset(seed=900_000)
        row = int(env.world.team_rows(PREDATOR)[0])
        assert float(env.world.energy[row]) == MAX_ENERGY
        action = np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32)
        drains = []
        for _ in range(40):
            before = float(env.world.energy[row])
            env.step({agent: action for agent in env.agents})
            if float(np.linalg.norm(env.world.velocities[row])) > 2.0:
                drains.append(before - float(env.world.energy[row]))
        env.close()
        expected = (
            config.metabolism.base_drain + config.metabolism.move_drain
        ) * STEP_SECONDS
        assert len(drains) >= 20, f"{tag} gave too few moving steps to average"
        assert np.allclose(drains, expected, atol=1e-4), (
            f"{tag} charges {np.mean(drains):.5f} energy per moving step against a "
            f"solved {expected:.5f}"
        )


def test_the_episode_ceiling_is_where_base_drain_falls_to_rest_regen() -> None:
    """633 steps is the last legal length, and the guard is what makes it so.

    Holding the requirement constant lowers ``base_drain`` as the episode grows, and
    ``MetabolismConfig.__post_init__`` refuses ``rest_regen >= base_drain`` because
    resting must slow starvation and never prevent it. That is a design property of
    this arena rather than a tuning choice, so the ceiling is reported instead of being
    dodged by lowering ``rest_regen``.
    """
    rest = MetabolismConfig().rest_regen
    assert solved_drain(CEILING_STEPS) > rest
    assert solved_drain(CEILING_STEPS + 1) <= rest
    # The last legal length loads; one step past it, and the 800 step episode listed
    # as illegal, are both refused by the arena rather than by a comment.
    MetabolismConfig(base_drain=solved_drain(CEILING_STEPS))
    for steps in (CEILING_STEPS + 1, 800):
        with pytest.raises(ValueError, match="strictly less than base_drain"):
            MetabolismConfig(base_drain=solved_drain(steps))


def test_no_arm_makes_resting_a_net_gain_and_the_longest_one_is_close(
    tmp_path: Path,
) -> None:
    """Every arm keeps energy monotone for an agent that never eats, 600 steps by 0.17.

    The margin is worth stating because it is what the ceiling is made of: at 600 steps
    a resting Predator still loses 0.167 energy per second, and one arm further out it
    would gain.
    """
    for _, tag, config in arms(tmp_path):
        net = config.metabolism.base_drain - config.metabolism.rest_regen
        assert net > 0.0, f"{tag} makes resting survivable"
    longest = max(TIME.levels, key=lambda values: values[0])
    assert longest[1] - MetabolismConfig().rest_regen == pytest.approx(0.167, abs=0.001)


def test_the_lengthened_arms_make_idling_survivable_and_that_is_recorded(
    tmp_path: Path,
) -> None:
    """The confound the arms cannot avoid, pinned so it cannot change silently.

    Matching the *moving* cost inverts the *resting* one. A Predator commanded to stand
    still burns ``base_drain - rest_regen`` per second: 130 energy over the default
    episode against the 100 it holds, but only 70 at 400 steps and 10 at 600. So the
    energy-matched arms hand the Predator team a survivable idle strategy the default
    does not have, and no pair of the permitted dials can hold both costs constant --
    at 600 steps it would need ``rest_regen`` of -0.5.

    This is measured end to end rather than argued: the episode is played out with a
    zero-thrust action. A null result at 600 steps has to be read against it, so the
    report also measures whether the trained policies actually take the option.
    """
    survives = {}
    for _, tag, config in arms(tmp_path):
        env = ApexMatrixEnv(
            num_predators=config.env.num_predators,
            num_prey=config.env.num_prey,
            num_obstacles=config.env.num_obstacles,
            num_food=0,
            max_cycles=config.env.max_cycles,
            arena_size=config.env.arena_size,
            metabolism=config.metabolism,
        )
        env.reset(seed=900_000)
        row = int(env.world.team_rows(PREDATOR)[0])
        action = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        while env.agents and env.world.alive[row]:
            env.step({agent: action for agent in env.agents})
        survives[tag] = (bool(env.world.alive[row]), float(env.world.energy[row]))
        env.close()

    assert survives["t200"][0] is False, "the default must starve an idle Predator"
    assert survives["naive400"][0] is False
    for tag in ("t400", "t600"):
        alive, energy = survives[tag]
        assert alive is True, f"{tag} no longer lets an idle Predator survive"
        assert energy > 25.0, f"{tag} idle survivor held only {energy:.2f} energy"
    # 300 steps is the knife-edge: the resting requirement is -0.01 energy, so an idle
    # Predator arrives at truncation with the episode's whole stock spent.
    alive, energy = survives["t300"]
    assert alive is True and energy < 1.0, f"t300 idle survivor held {energy:.3f}"


def test_every_arm_holds_the_policy_update_budget_and_the_best_integer_step_budget(
    tmp_path: Path,
) -> None:
    """80 policy updates at every length, and the closest step count integers allow.

    Steps per iteration is ``episodes_per_iteration x max_cycles``, so tripling the
    episode without touching the episode count would triple the data each update sees
    and the arm would get more *training* as well as more *time*. The number of updates
    is the optimization budget and is held exactly; the step count is held as closely as
    integer episode counts allow, and this asserts that no other integer would be
    closer -- which is what makes the residual a constraint rather than a choice.
    """
    assert ("training", "iterations") not in TIME.fields_moved
    for values, tag, config in arms(tmp_path):
        episodes = config.training.episodes_per_iteration
        nominal = ITERATIONS * episodes * config.env.max_cycles
        error = abs(nominal - DEFAULT_TRAIN_STEPS)
        assert error <= BUDGET_TOLERANCE * DEFAULT_TRAIN_STEPS, (
            f"{tag} trains on {nominal} steps against the reference's "
            f"{DEFAULT_TRAIN_STEPS}, which is outside the stated tolerance"
        )
        for candidate in range(1, 11):
            other = ITERATIONS * candidate * config.env.max_cycles
            assert error <= abs(other - DEFAULT_TRAIN_STEPS), (
                f"{tag} would land closer to the step budget at "
                f"{candidate} episodes/iteration than at {episodes}"
            )


def zero_counts() -> dict[str, float]:
    """Return the probe's counter dict with every field at zero.

    Built from a real empty :class:`Probe` rather than written out by hand, so a
    counter added to ``probe_counts`` without a denominator to divide it by shows up
    here instead of silently defaulting.
    """
    return probe_counts(Probe(4, 8))


def test_event_rates_are_reported_per_step_and_not_only_per_episode() -> None:
    """Tripling the episode must move the per-episode column and not the rate column.

    This is the denominator defect that a lengthened arm produces for free: an episode
    is not a fixed amount of time once ``max_cycles`` is a swept field, so every
    per-episode figure inflates by the length ratio while the underlying behaviour is
    unchanged. Both halves are asserted -- that the per-episode columns *do* triple, so
    the test cannot pass by both columns being rates.
    """
    shared = {
        "episodes": 10.0,
        "victims": 10.0,
        "wedge_steps": 400.0,
        "wedge_fires": 200.0,
        "none_steps": 4000.0,
        "none_fires": 1000.0,
    }
    short = zero_counts()
    short.update(shared)
    short.update(
        {
            "decision_steps": 2000.0,
            "pred_steps": 6000.0,
            "prey_steps": 12000.0,
            "attempts": 300.0,
            "strikes_landed": 60.0,
            "kills": 20.0,
            "grazes": 100.0,
        }
    )
    long = zero_counts()
    long.update(shared)
    long.update(
        {
            "decision_steps": 6000.0,
            "pred_steps": 18000.0,
            "prey_steps": 36000.0,
            "attempts": 900.0,
            "strikes_landed": 180.0,
            "kills": 60.0,
            "grazes": 300.0,
        }
    )
    brief = behaviour(short, 1.0)
    lengthy = behaviour(long, 1.0)
    for key in ("attempts/ep", "strikes landed/ep"):
        assert lengthy[key] == pytest.approx(3.0 * brief[key]), (
            f"{key} is a per-episode total and must inflate with the episode; it is "
            "reported beside a rate rather than instead of one"
        )
    for key in (
        "attempts/1k pred-steps",
        "strikes/1k pred-steps",
        "kills/200 steps",
        "grazes/1k prey-steps",
    ):
        assert lengthy[key] == pytest.approx(brief[key]), (
            f"{key} claims to be a rate per unit of time and moved when only the "
            "episode length did"
        )
    assert brief["attempts/1k pred-steps"] == pytest.approx(50.0)
    assert brief["kills/200 steps"] == pytest.approx(2.0)


def test_the_raw_killers_count_is_reported_beside_the_within_cycle_one() -> None:
    """Both pack columns exist and are different quantities.

    The raw count credits a Predator whose damage the victim healed off entirely, and a
    longer episode gives more room for exactly that scattered lone wounding -- so the
    raw figure can rise on time alone while nothing converged. The within-cycle figure
    is the one the discriminator is written on, and the honest comparison between them
    is the excess over the floor of 1, since one killer per kill is the minimum either
    can read.
    """
    counts = zero_counts()
    counts.update(
        {
            "episodes": 12.0,
            "decision_steps": 2400.0,
            "pred_steps": 6000.0,
            "prey_steps": 12000.0,
            "victims": 10.0,
            "killers_in_cycle": 11.0,
            "killers_raw": 21.0,
            "wedge_steps": 400.0,
            "wedge_fires": 200.0,
            "none_steps": 4000.0,
            "none_fires": 1000.0,
        }
    )
    read = behaviour(counts, 1.0)
    assert read["killers/kill (cyc)"] == pytest.approx(1.1)
    assert read["killers/kill (raw)"] == pytest.approx(2.1)
    # The excess over the floor, which is how the gap between the two is quoted.
    assert (read["killers/kill (raw)"] - 1.0) == pytest.approx(
        11.0 * (read["killers/kill (cyc)"] - 1.0)
    )


def test_separation_and_idling_are_means_over_samples_not_over_episodes() -> None:
    """Doubling the episodes must not move a per-sample mean.

    ``pred-pred sep m`` and ``pred stalled frac`` are the two columns the second half of
    the discriminator is read off, and both are sums over (pair, step) and (Predator,
    step) samples. If either were divided by the episode count instead, a longer arm
    would appear to cluster or to idle purely because it had more steps in it.
    """
    small = zero_counts()
    small.update(
        {
            "episodes": 6.0,
            "decision_steps": 1200.0,
            "pred_steps": 4000.0,
            "prey_steps": 8000.0,
            "victims": 4.0,
            "separation_sum": 12000.0,
            "separation_n": 400.0,
            "stalled_sum": 800.0,
            "stalled_n": 4000.0,
            "pred_speed_sum": 8000.0,
            "wedge_steps": 400.0,
            "wedge_fires": 200.0,
            "none_steps": 4000.0,
            "none_fires": 1000.0,
        }
    )
    doubled = zero_counts()
    doubled.update(small)
    for key in (
        "episodes",
        "decision_steps",
        "pred_steps",
        "prey_steps",
        "separation_sum",
        "separation_n",
        "stalled_sum",
        "stalled_n",
        "pred_speed_sum",
    ):
        doubled[key] = small[key] * 2.0
    read = behaviour(small, 1.0)
    assert read["pred-pred sep m"] == pytest.approx(30.0)
    assert read["pred stalled frac"] == pytest.approx(0.2)
    assert read["pred speed m/s"] == pytest.approx(2.0)
    for key in ("pred-pred sep m", "pred stalled frac", "pred speed m/s"):
        assert behaviour(doubled, 1.0)[key] == pytest.approx(read[key])


def test_the_pack_columns_carry_the_integer_they_are_made_of() -> None:
    """A mean of 1.13 over 30 victims is four co-attacked kills, and must say so.

    The mean is a coarse reading of a small integer: one more multi-killer victim moves
    it by 1/victims, which is 0.033 at 30 victims and 0.014 at 73. Two arms can differ
    by 0.065 on the mean and by two kills in fact, so the count and the share are
    reported beside it. ``naive400`` is why: it reads the highest ``killers/kill (cyc)``
    in the experiment on 30 victims while 0.000 of 4 Predators survive.

    Built from a real :class:`Probe` rather than from counters, because the thing being
    tested is the threshold -- ``>= 2`` and not ``>= 1`` -- and that lives in the
    reducer.
    """
    probe = Probe(4, 8)
    probe.episodes = 12
    probe.lengths = [200] * 12
    probe.predator_energy = [50.0] * 4000
    probe.prey_energy = [50.0] * 8000
    # Ten victims: seven killed by one Predator, two by two, one by three.
    probe.killers_within_cycle = [1] * 7 + [2, 2, 3]
    probe.killers_per_victim = [1] * 7 + [2, 3, 4]
    probe.ready_with_target = [1.0, 0.0] * 200
    probe.ready_without_target = [1.0, 0.0, 0.0] * 400
    read = behaviour(probe_counts(probe), 1.0)
    assert read["victims"] == 10.0
    assert read["multi-killer victims"] == 3.0
    assert read["share of victims 2+"] == pytest.approx(0.3)
    # The mean is 1.4 on the same data: three kills carry it, and the two readings are
    # not interchangeable.
    assert read["killers/kill (cyc)"] == pytest.approx(1.4)
    assert read["killers/kill (raw)"] == pytest.approx(1.6)


def test_the_reports_premise_constants_are_pinned_to_something_that_is_not_a_literal(
    tmp_path: Path,
) -> None:
    """The four numbers the printed premise table is built from, each held to a fact.

    Importing them is only half a guard: an imported constant that nothing asserts
    against is as free to be wrong as a duplicated one. ``DEFAULT_NEED`` is held by
    the energy-match test, ``CEILING_STEPS`` by the ceiling test and
    ``DEFAULT_TRAIN_STEPS`` by the budget test -- but only to within 20% there, so the
    reference arm's exact budget is pinned here, and ``REALIZED_KILL_ENERGY`` had
    nothing at all.

    ``REALIZED_KILL_ENERGY`` = 55.7 is a *measurement*
    (``scripts/m3d_swing_value.py``) and cannot be re-derived from the config, so what
    is pinned is what the report quotes it for: the 1.62 kills every arm's task is
    argued in, and that a kill banks less than its nominal price because the payout is
    capped at ``MAX_ENERGY``.
    """
    reference = TrainerConfig.load(BASE_CONFIG)
    assert (
        ITERATIONS
        * reference.training.episodes_per_iteration
        * reference.env.max_cycles
        == DEFAULT_TRAIN_STEPS
    ), "the reference arm's own budget is not the number every other arm is held to"
    assert moving_need(reference) == pytest.approx(DEFAULT_NEED, abs=NEED_TOLERANCE)
    assert reference.env.max_cycles < CEILING_STEPS
    assert DEFAULT_NEED / REALIZED_KILL_ENERGY == pytest.approx(1.62, abs=0.01), (
        f"{REALIZED_KILL_ENERGY} energy a kill does not reproduce the 1.62 kills the "
        "premise table prints and every arm on the axis is solved to hold"
    )
    assert REALIZED_KILL_ENERGY < reference.metabolism.capture_energy
    for values, tag, config in arms(tmp_path):
        if TIME.on_axis(values):
            continue
        # The control arm's 5.03 kills: the figure the premise was checked on, and the
        # reason naive400 was trained and read before any other arm.
        assert moving_need(config) / REALIZED_KILL_ENERGY == pytest.approx(
            5.03, abs=0.01
        ), f"{tag} no longer demands the 5.03 kills the premise table prints"


def test_the_two_idling_columns_are_measured_at_the_thresholds_they_claim(
    tmp_path: Path,
) -> None:
    """0.3 m/s is stalled in one column, moving in the other, and moving in the arena.

    ``pred stalled frac`` is measured at 0.5 m/s; ``_update_physiology`` charges the
    resting rate only below ``MOVING_SPEED_EPS`` = 0.1. That 5x mismatch is why the
    first reading of these arms could report 7.1% -> 13.9% "idling" and attribute part
    of a fall in coordination to a metabolic loophole that was occupied a fifth as
    often -- a Predator drifting at 0.3 m/s is counted stalled there and is charged
    the full *moving* rate in the arena.

    Both columns are driven through the probe's own sampler, and the rest-branch cases
    **bracket the arena's constant at plus and minus 10%** rather than sitting at round
    numbers near it. That is what makes a literal detectable: a probe that hardcoded
    0.1 would keep agreeing with ``MOVING_SPEED_EPS`` for as long as the constant is
    0.1 and disagree the moment it moves, which is exactly the case these two speeds
    catch. The 0.3 m/s case is the mismatch itself, and is a fact about today's two
    thresholds rather than a relative one, so the ratio between them is asserted first.
    """
    assert 0.5 / MOVING_SPEED_EPS == pytest.approx(5.0), (
        "the two idling columns no longer stand in the 5x ratio the cases below are "
        f"chosen for: MOVING_SPEED_EPS is {MOVING_SPEED_EPS} against the 0.5 m/s the "
        "stalled column is measured at"
    )
    _, _, config = arms(tmp_path)[0]
    env = ApexMatrixEnv(
        num_predators=config.env.num_predators,
        num_prey=config.env.num_prey,
        num_obstacles=config.env.num_obstacles,
        num_food=0,
        max_cycles=config.env.max_cycles,
        arena_size=config.env.arena_size,
        metabolism=config.metabolism,
    )
    env.reset(seed=900_000)
    probe = Probe(config.env.num_predators, config.env.num_prey)
    # Thrust and trigger both held down, so nothing in the sampler depends on the
    # action: what is being measured is the velocity predicate alone.
    action = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    rows = env.world.team_rows(PREDATOR)
    for speed, stalled, resting in (
        # Just inside and just outside the arena's own threshold.
        (MOVING_SPEED_EPS * 0.9, 1.0, 1.0),
        (MOVING_SPEED_EPS * 1.1, 1.0, 0.0),
        # The 5x mismatch: stalled in the report, charged the moving rate in the arena.
        (0.3, 1.0, 0.0),
        (3.0, 0.0, 0.0),
    ):
        probe.stalled.clear()
        probe.rest_branch.clear()
        env.world.velocities[rows] = [speed, 0.0]
        observe(env, probe, {agent: action for agent in env.agents})
        assert (
            probe.stalled == [stalled] * rows.size
        ), f"{speed:.3f} m/s read {probe.stalled} on the 0.5 m/s column"
        assert (
            probe.rest_branch == [resting] * rows.size
        ), f"{speed:.3f} m/s read {probe.rest_branch} on the arena's own rest branch"
    # And the counters reach the reported columns rather than stopping at the probe.
    probe.stalled.clear()
    probe.rest_branch.clear()
    half = rows.size // 2
    env.world.velocities[rows[:half]] = [MOVING_SPEED_EPS * 0.9, 0.0]
    env.world.velocities[rows[half:]] = [0.3, 0.0]
    observe(env, probe, {agent: action for agent in env.agents})
    env.close()
    read = behaviour(probe_counts(probe), 1.0)
    assert read["pred stalled frac"] == 1.0
    assert read["pred rest-branch frac"] == pytest.approx(0.5)
