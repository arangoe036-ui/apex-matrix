"""Milestone 6: teammates' motion in the observation, and a metric that needs no hit.

Two things are built in this milestone and they are separable, which is why the file
is in two halves:

* **The encirclement instrument**, which is measured on Milestone 5's arms *before* the
  observation widens and retires their checkpoints. Every coordination column this
  project owns is a function of damage -- ``killers per kill`` counts two Predators
  damaging one Prey inside a strike cycle -- so two Predators penning a Prey between
  them and never landing a hit read as no coordination at all. That makes "they are
  trying to coordinate and it is not good" unfalsifiable, and
  ``test_encirclement_fires_with_no_damage_dealt_at_all`` is the test that it is not.
* **The neighbour motion channels.** A Predator's neighbour slot carried
  ``[distance, bearing, health]``: where a teammate stands and how hurt it is, and
  nothing about where it is going. The critic has had ``[x, y, vx, vy, ...]`` since
  Milestone 3c, so the value function could see two Predators converging while no actor
  could execute it. ``test_the_old_neighbour_block_was_blind_to_a_teammates_motion``
  pins both halves of that asymmetry as measurements rather than as claims.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.tuning_report import behaviour, probe_counts
from scripts.viewer_behaviour_probe import (
    ENCIRCLE_RADIUS,
    WIDE_SPREAD_DEG,
    Probe,
    observe,
    uniform_encirclement_reference,
)
from src.envs import observation as obs
from src.envs.core_env import ApexMatrixEnv
from tests import fixtures

SEED = 13
STILL = np.zeros(4, dtype=np.float32)


def _placed(
    predators: list[tuple[float, float]],
    prey: list[tuple[float, float]],
    arena: float = 200.0,
) -> ApexMatrixEnv:
    """Return an empty arena with each team parked at the given positions."""
    environment = ApexMatrixEnv(
        num_predators=len(predators),
        num_prey=len(prey),
        num_obstacles=0,
        num_food=0,
        max_cycles=64,
        arena_size=arena,
    )
    environment.reset(seed=SEED)
    world = environment.world
    for team, positions in (("predator", predators), ("prey", prey)):
        for index, position in enumerate(positions):
            agent = world.agents[f"{team}_{index}"]
            agent.position[:] = position
            agent.velocity[:] = 0.0
            agent.orientation = 0.0
    return environment


def _sampled(environment: ApexMatrixEnv) -> Probe:
    """Return a probe carrying one step's worth of geometry for this arena."""
    probe = Probe(environment.num_predators, environment.num_prey)
    observe(environment, probe, {agent: STILL for agent in environment.agents})
    return probe


# --- The encirclement instrument ----------------------------------------------


def test_opposite_sides_read_180_degrees_and_shoulder_to_shoulder_reads_zero() -> None:
    """The two ends of the scale the metric claims, measured in the arena.

    This is the whole reading: 180 degrees is a Prey with a Predator on either side, 0
    is two Predators arriving from the same direction. An implementation that took the
    unsigned bearing difference without wrapping it into ``[-pi, pi]`` reads the first
    case correctly and the second one at 360.
    """
    penned = _sampled(_placed([(110.0, 100.0), (90.0, 100.0)], [(100.0, 100.0)]))
    assert penned.encircle_spread == pytest.approx([180.0], abs=1e-4)
    assert penned.encircle_opportunity == [1.0]
    assert penned.encircle_pack == [2.0]

    abreast = _sampled(_placed([(110.0, 100.0), (112.0, 100.0)], [(100.0, 100.0)]))
    assert abreast.encircle_spread == pytest.approx([0.0], abs=1e-4)

    # And a right angle, so the scale is not merely two special cases.
    square = _sampled(_placed([(110.0, 100.0), (100.0, 110.0)], [(100.0, 100.0)]))
    assert square.encircle_spread == pytest.approx([90.0], abs=1e-4)

    # The case the wrap exists for: two Predators 20 degrees apart, straddling the
    # -180/+180 seam of the bearing. Their raw bearing difference is 340 degrees and the
    # separation is 20, so an implementation that takes the unsigned difference without
    # wrapping reports this pair as the most encircling in the experiment when it is
    # nearly the least.
    seam = _sampled(
        _placed(
            [
                (
                    100.0 - 10.0 * np.cos(np.radians(10.0)),
                    100.0 + 10.0 * np.sin(np.radians(10.0)),
                ),
                (
                    100.0 - 10.0 * np.cos(np.radians(10.0)),
                    100.0 - 10.0 * np.sin(np.radians(10.0)),
                ),
            ],
            [(100.0, 100.0)],
        )
    )
    assert seam.encircle_spread == pytest.approx([20.0], abs=1e-3)
    # 90 degrees is the boundary and it is excluded, not included: the reported share is
    # of pairs *exceeding* it.
    assert square.summary()["share of pairs >90 deg"] == 0.0


def test_a_predator_outside_the_radius_contributes_no_pair() -> None:
    """The radius gates the sample, and it gates it at ``ENCIRCLE_RADIUS`` exactly.

    Without the gate every Predator in the arena would pair with every other around
    every Prey, and the column would measure the spawn distribution.
    """
    inside = ENCIRCLE_RADIUS - 1.0
    outside = ENCIRCLE_RADIUS + 1.0
    near = _sampled(
        _placed([(100.0 + inside, 100.0), (100.0 - inside, 100.0)], [(100.0, 100.0)])
    )
    assert len(near.encircle_spread) == 1

    far = _sampled(
        _placed([(100.0 + inside, 100.0), (100.0 - outside, 100.0)], [(100.0, 100.0)])
    )
    assert far.encircle_spread == []
    # One Predator in range is not an encirclement, and the Prey-step is still counted
    # in the denominator as an opportunity that did not occur.
    assert far.encircle_opportunity == [0.0]
    assert far.encircle_pack == []
    assert far.encircle_possible == [1.0]


def test_three_predators_contribute_every_pair_and_not_one_sample() -> None:
    """The unit of observation is a Predator *pair*, and not a Prey.

    Three Predators inside the radius are three pairs, so "the fraction of
    pair-observations above 90 degrees" has a denominator. Counting one sample per Prey
    instead would silently weight a three-Predator convergence the same as a two.
    """
    probe = _sampled(
        _placed(
            [(110.0, 100.0), (90.0, 100.0), (100.0, 110.0)],
            [(100.0, 100.0)],
        )
    )
    assert len(probe.encircle_spread) == 3
    assert sorted(probe.encircle_spread) == pytest.approx([90.0, 90.0, 180.0], abs=1e-4)
    assert probe.encircle_pack == [3.0]
    assert probe.encircle_opportunity == [1.0]
    reading = probe.summary()
    assert reading["encircle spread deg"] == pytest.approx(120.0, abs=1e-4)
    assert reading["share of pairs >90 deg"] == pytest.approx(1.0 / 3.0)
    assert reading["preds per encircled prey"] == 3.0


def test_every_prey_is_measured_and_two_prey_are_two_denominators() -> None:
    """The samples are per Prey as well as per pair; one Prey does not stand for
    both."""
    probe = _sampled(
        _placed(
            [(110.0, 100.0), (90.0, 100.0)],
            [(100.0, 100.0), (100.0, 20.0)],
        )
    )
    # The first Prey is penned; the second is 80 m away from both Predators.
    assert len(probe.encircle_spread) == 1
    assert sorted(probe.encircle_opportunity) == [0.0, 1.0]
    assert probe.encircle_possible == [1.0, 1.0]
    assert probe.summary()["encircled prey frac"] == 0.5


def test_a_dead_predator_cannot_encircle_anything() -> None:
    """Death removes an animal from the geometry, not merely from the reward.

    ``team_rows`` filters on ``alive`` and the probe reads through it; a version that
    read the full roster would keep crediting a corpse with holding one side of a Prey,
    which is the mean-over-dead-slots defect this project has already found twice.
    """
    environment = _placed([(110.0, 100.0), (90.0, 100.0)], [(100.0, 100.0)])
    assert len(_sampled(environment).encircle_spread) == 1
    environment.world.agents["predator_1"].alive = False
    dead = _sampled(environment)
    assert dead.encircle_spread == []
    assert dead.encircle_opportunity == [0.0]
    # And with only one Predator left alive, encirclement was not possible at all --
    # which is a different statement from "did not happen" and is recorded apart.
    assert dead.encircle_possible == [0.0]


def test_encirclement_fires_with_no_damage_dealt_at_all() -> None:
    """The point of the whole instrument: coordination with nothing landed.

    Two Predators hold opposite sides of a Prey for the length of an episode and never
    pull a trigger. Every damage-derived coordination column in this project reads
    exactly nothing -- no victims, so ``killers per kill`` has no denominator -- while
    encirclement reads its maximum. If this test ever passes with the encirclement
    columns empty, the metric has not added a reading and Milestone 6.2 bought nothing.
    """
    environment = _placed([(110.0, 100.0), (90.0, 100.0)], [(100.0, 100.0)])
    probe = Probe(environment.num_predators, environment.num_prey)
    world = environment.world
    for _ in range(20):
        observe(environment, probe, {agent: STILL for agent in environment.agents})
        # Re-parked every step: standing still is not free -- an agent drifts under
        # collision response and the metabolic drain, and the pen has to be held.
        world.agents["predator_0"].position[:] = (110.0, 100.0)
        world.agents["predator_1"].position[:] = (90.0, 100.0)
        world.agents["prey_0"].position[:] = (100.0, 100.0)
        environment.step({agent: STILL for agent in environment.agents})
    probe.episodes = 1
    probe.lengths = [20]
    counts = probe_counts(probe)
    reading = behaviour(counts, 1.0)

    assert counts["victims"] == 0.0
    assert counts["strikes_landed"] == 0.0
    assert float(world.damage_dealt.sum()) == 0.0
    # Every damage-derived column is undefined, which is the defect being fixed.
    assert np.isnan(reading["killers/kill (cyc)"])
    assert np.isnan(reading["share of victims 2+"])
    # And the new one is defined, at the top of its range.
    assert counts["encircle_pairs"] == 20.0
    assert reading["encircle spread deg"] == pytest.approx(180.0, abs=1e-4)
    assert reading["share of pairs >90 deg"] == 1.0
    assert reading["encircled prey frac"] == 1.0


def test_the_geometric_null_is_isotropic_where_the_walls_cannot_reach() -> None:
    """Uniform positions give 90 degrees and half the pairs above it, as they must.

    The null is what "above chance" is measured against, so it is checked against the
    one value it can be derived: two independent uniform bearings separate by 90 degrees
    in expectation and exceed 90 degrees exactly half the time. In a large arena the
    walls are far from the radius and the measured null has to land there; the shipped
    80 m arena pulls both down, and that is why the number is measured per arena rather
    than assumed to be 90.

    This is also the test that covers the angle arithmetic end to end: a missing wrap
    into ``[-pi, pi]``, a degrees/radians confusion or a squared distance compared
    against a linear radius all move these two numbers a long way.
    """
    isotropic = _isotropic_null(draws=4000)
    assert isotropic["pairs"] == 4000.0, isotropic
    assert isotropic["spread"] == pytest.approx(90.0, abs=1.5), isotropic
    assert isotropic["wide"] == pytest.approx(0.5, abs=0.02), isotropic

    # The shipped arena is 80 m against a 25 m radius, so a Prey near a wall can only be
    # approached from one side and its own null sits BELOW the isotropic value. Measured
    # rather than assumed, because it is the figure a trained arm is compared against.
    shipped = uniform_encirclement_reference(fixtures.arm("m3d_cost_c000"), draws=1500)
    assert shipped["pairs"] > 500.0, shipped
    assert 80.0 < shipped["encircle spread deg"] < 90.0, shipped
    assert 0.40 < shipped["share of pairs >90 deg"] < 0.50, shipped


def _isotropic_null(draws: int) -> dict[str, float]:
    """Return the encirclement figures for two Predators drawn isotropically.

    One Prey with two Predators uniform on the disc of radius ``ENCIRCLE_RADIUS`` around
    it, which is the one configuration whose answer is derivable rather than measured:
    the bearings are independent and uniform, so their wrapped separation is uniform on
    ``[0, 180]`` degrees, with mean exactly 90 and half of it above 90. Sampling the
    whole arena instead cannot do this job -- at a 25 m radius in an arena wide enough
    for the walls not to matter, two Predators are almost never on the same Prey and the
    sample is empty.
    """
    from scripts.viewer_behaviour_probe import _observe_encirclement

    rng = np.random.default_rng(0)
    probe = Probe(2, 1)
    prey = np.array([[100.0, 100.0]], dtype=np.float32)
    for _ in range(draws):
        angle = rng.uniform(0.0, 2.0 * np.pi, size=2)
        radius = ENCIRCLE_RADIUS * np.sqrt(rng.uniform(0.0, 1.0, size=2))
        predators = prey + (
            radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        ).astype(np.float32)
        offsets = prey[None, :, :] - predators[:, None, :]
        gaps = np.sqrt(np.einsum("pqd,pqd->pq", offsets, offsets))
        _observe_encirclement(probe, offsets, gaps)
    spread = np.asarray(probe.encircle_spread)
    return {
        "spread": float(spread.mean()),
        "wide": float(np.mean(spread > WIDE_SPREAD_DEG)),
        "pairs": float(spread.size),
    }


# --- The frozen Milestone 5 column --------------------------------------------


def test_the_frozen_column_records_the_instrument_it_was_measured_with() -> None:
    """The frozen arms are unrepeatable, so the comparison has to be guarded.

    ``scripts/m6_frozen_m5.py`` holds Milestone 5's four arms measured at observation
    width 120, before M6.1 made their checkpoints unloadable. Nothing in it can be
    re-derived, so the one thing that can go wrong is silent: the *instrument* changing
    underneath it, leaving the reference column and the live column as two different
    quantities with the same name. ``check_frozen`` refuses exactly that, and here it is
    shown refusing it.
    """
    from scripts.m6_frozen_m5 import FROZEN
    from scripts.m6_intent_report import check_frozen

    assert set(FROZEN["arms"]) == {"ref", "fast", "fasthide", "hide"}
    assert FROZEN["observation width"] == 120
    assert FROZEN["fields per neighbour"] == 3
    check_frozen(FROZEN)

    for key, wrong in (
        ("encircle radius", ENCIRCLE_RADIUS + 5.0),
        ("wide spread deg", WIDE_SPREAD_DEG + 10.0),
        ("eval layouts", 3),
        ("control draws", 1),
    ):
        tampered = dict(FROZEN)
        tampered[key] = wrong
        with pytest.raises(AssertionError, match=key):
            check_frozen(tampered)


def test_the_frozen_arms_carry_every_column_the_comparison_reads() -> None:
    """A missing column would surface as a KeyError hours into a report run.

    The freeze is the only chance to record these arms, so what it recorded is checked
    against what the report asks of it: three seeds of behaviour, the pooled row, the
    uniform-random control, and the ecosystem columns the context table reads.
    """
    from scripts.m6_frozen_m5 import FROZEN
    from scripts.m6_intent_report import CONTEXT, ENCIRCLEMENT, JOINT

    for tag, arm in FROZEN["arms"].items():
        assert len(arm["behaviour"]) == 3, tag
        for source in [
            arm["behaviour pooled"],
            arm["behaviour control"],
            *arm["behaviour"],
        ]:
            for key in ENCIRCLEMENT + JOINT + CONTEXT:
                assert key in source, (tag, key)
                assert np.isfinite(source[key]), (tag, key)
        assert arm["behaviour pooled"]["encircle pairs"] > 1000.0, tag
        for reading in arm["trained"]:
            assert "pred survivors" in reading, tag


# --- The neighbour motion channels --------------------------------------------

CLOSING = 3
CROSSING = 4


def _ally_slot(vector: np.ndarray, slot: int) -> np.ndarray:
    """Return the five fields of one ally slot of a density block."""
    start = obs.SELF_STATE_DIM + obs.RAYCAST_DIM + obs.NEIGHBOR_FIELDS * slot
    return vector[start : start + obs.NEIGHBOR_FIELDS]


def _pair(
    observer: tuple[float, float],
    neighbour: tuple[float, float],
    velocity: tuple[float, float],
    observer_velocity: tuple[float, float] = (0.0, 0.0),
    orientation: float = 0.0,
) -> np.ndarray:
    """Return ``predator_0``'s observation with one teammate placed and moving."""
    environment = ApexMatrixEnv(
        num_predators=2,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=16,
        arena_size=400.0,
    )
    environment.reset(seed=SEED)
    world = environment.world
    world.agents["predator_0"].position[:] = observer
    world.agents["predator_0"].velocity[:] = observer_velocity
    world.agents["predator_0"].orientation = orientation
    world.agents["predator_1"].position[:] = neighbour
    world.agents["predator_1"].velocity[:] = velocity
    # Far away, so it never becomes the nearest anything and never collides.
    world.agents["prey_0"].position[:] = (380.0, 380.0)
    world.agents["prey_0"].velocity[:] = 0.0
    return obs.build_observation("predator_0", world)


def test_closing_is_the_rate_the_gap_shrinks_and_crossing_is_the_sweep() -> None:
    """The two channels, at the four cases that define their signs.

    The normalizer is the sum of the two agents' sprint ceilings, so a teammate running
    straight at a stationary observer at half of that sum reads 0.5. Every number below
    is derived from the arena's own constants rather than eyeballed.
    """
    ceiling = obs.TraitConfig().sprint_ceiling(obs.PREDATOR)
    normalizer = ceiling + ceiling
    speed = 8.0

    # Straight in: all closing, no crossing.
    inbound = _ally_slot(_pair((100.0, 100.0), (140.0, 100.0), (-speed, 0.0)), 0)
    assert inbound[CLOSING] == pytest.approx(speed / normalizer, rel=1e-5)
    assert inbound[CROSSING] == pytest.approx(0.0, abs=1e-6)

    # Straight out: the same magnitude, negative. A teammate leaving is not a teammate
    # arriving, and a sign error here is the whole channel.
    outbound = _ally_slot(_pair((100.0, 100.0), (140.0, 100.0), (speed, 0.0)), 0)
    assert outbound[CLOSING] == pytest.approx(-speed / normalizer, rel=1e-5)
    assert outbound[CROSSING] == pytest.approx(0.0, abs=1e-6)

    # Across the line of sight, anticlockwise about the observer: all crossing,
    # positive, and no closing at all.
    sweep = _ally_slot(_pair((100.0, 100.0), (140.0, 100.0), (0.0, speed)), 0)
    assert sweep[CLOSING] == pytest.approx(0.0, abs=1e-6)
    assert sweep[CROSSING] == pytest.approx(speed / normalizer, rel=1e-5)

    # And clockwise is the other sign.
    back = _ally_slot(_pair((100.0, 100.0), (140.0, 100.0), (0.0, -speed)), 0)
    assert back[CROSSING] == pytest.approx(-speed / normalizer, rel=1e-5)


def test_the_channels_are_relative_so_formation_reads_zero() -> None:
    """Two Predators running side by side at the same velocity are not closing.

    This is the reading that decides the frame. Under a neighbour-absolute convention
    both channels would report a large motion for a gap that is not changing at all,
    which is the opposite of what the mechanic needs -- holding formation is the thing a
    pack does. Under the relative convention the pair reads exactly zero, and the same
    teammate seen by an observer that is *not* moving reads its full speed.
    """
    formation = _ally_slot(
        _pair((100.0, 100.0), (140.0, 100.0), (6.0, 3.0), observer_velocity=(6.0, 3.0)),
        0,
    )
    assert formation[CLOSING] == pytest.approx(0.0, abs=1e-6)
    assert formation[CROSSING] == pytest.approx(0.0, abs=1e-6)
    # The identical teammate motion, read by a stationary observer, is not zero -- so
    # the
    # zero above is a statement about the frame and not about the arithmetic being dead.
    moving = _ally_slot(_pair((100.0, 100.0), (140.0, 100.0), (6.0, 3.0)), 0)
    assert abs(moving[CLOSING]) > 0.1
    assert abs(moving[CROSSING]) > 0.05
    # An observer closing on a stationary teammate reads positive closing: the gap is
    # what the channel is about, whichever animal is doing the moving.
    approaching = _ally_slot(
        _pair((100.0, 100.0), (140.0, 100.0), (0.0, 0.0), observer_velocity=(6.0, 0.0)),
        0,
    )
    assert approaching[CLOSING] == pytest.approx(
        6.0 / (2.0 * obs.TraitConfig().sprint_ceiling(obs.PREDATOR)), rel=1e-5
    )


def test_the_motion_channels_ignore_the_observers_own_heading() -> None:
    """Closing and crossing are line-of-sight quantities, not body-frame ones.

    The bearing in field 1 is relative to facing and moves when the observer turns;
    these two are not, and deliberately so -- an interception is a translational problem
    and an observer's own rotation is something it commanded. Turning the observer 90
    degrees must move field 1 and leave fields 3 and 4 alone.
    """
    straight = _ally_slot(_pair((100.0, 100.0), (140.0, 100.0), (-4.0, 2.0)), 0)
    turned = _ally_slot(
        _pair((100.0, 100.0), (140.0, 100.0), (-4.0, 2.0), orientation=np.pi / 2.0), 0
    )
    assert straight[1] != pytest.approx(turned[1], abs=1e-3)
    assert straight[CLOSING] == pytest.approx(turned[CLOSING], abs=1e-7)
    assert straight[CROSSING] == pytest.approx(turned[CROSSING], abs=1e-7)


def test_an_absent_neighbour_carries_no_motion() -> None:
    """An empty slot pads to zero on both channels, beside the health sentinel.

    Zero is the honest pad -- an absent neighbour is neither approaching nor sweeping --
    and it needs no sentinel of its own because field 2 already makes absence
    unambiguous. What it must not do is inherit the previous slot's motion, which is
    what a stride bug in a five-field block looks like.
    """
    vector = _pair((100.0, 100.0), (140.0, 100.0), (-8.0, 3.0))
    for slot in range(1, obs.NEIGHBORS_PER_TEAM):
        fields = _ally_slot(vector, slot)
        assert fields[0] == 1.0, slot
        assert fields[2] == obs.ABSENT_NEIGHBOR_HEALTH, slot
        assert fields[CLOSING] == 0.0, slot
        assert fields[CROSSING] == 0.0, slot


def test_neither_motion_channel_can_reach_the_clip() -> None:
    """The normalizer is the exact supremum of the pair's relative speed.

    Structural half first: two Predators head-on, each held at its own sprint ceiling,
    is the worst case the physics admits -- the cap is enforced every tick and contact
    response only ever slows an agent -- and it reads exactly 1.0. Nothing can exceed
    it, so the ``[-1, 1]`` clip removes no information rather than silently flattening a
    band of speeds into one reading, which is the saturation defect Milestone 5 hit.
    """
    ceiling = obs.TraitConfig().sprint_ceiling(obs.PREDATOR)
    head_on = _ally_slot(
        _pair(
            (100.0, 100.0),
            (140.0, 100.0),
            (-ceiling, 0.0),
            observer_velocity=(ceiling, 0.0),
        ),
        0,
    )
    assert head_on[CLOSING] == pytest.approx(1.0, abs=1e-6)
    assert head_on[CLOSING] <= 1.0
    # Fleeing at the same pair of speeds is the other end, and equally exactly at -1.
    fleeing = _ally_slot(
        _pair(
            (100.0, 100.0),
            (140.0, 100.0),
            (ceiling, 0.0),
            observer_velocity=(-ceiling, 0.0),
        ),
        0,
    )
    assert fleeing[CLOSING] == pytest.approx(-1.0, abs=1e-6)


def test_no_motion_channel_saturates_in_a_real_rollout() -> None:
    """And in practice the peak sits well inside the bound, at both arms' traits.

    The measurement beside the structural argument, and the gate asks for it by name: a
    channel that reaches the clip is a defect this project has already found once. The
    peak is also checked from below, because a normalizer ten times too large would
    never clip either and would throw the channel's resolution away.
    """
    from src.envs.observation import TraitConfig

    from scripts.m3d_cost_sweep import HARE_PREDATOR_SPEED, HARE_PREY_SPEED

    slots = _motion_slots()
    for tag, traits in (
        ("reference", TraitConfig()),
        (
            "fast",
            TraitConfig(
                predator_max_speed=HARE_PREDATOR_SPEED, prey_max_speed=HARE_PREY_SPEED
            ),
        ),
    ):
        environment = ApexMatrixEnv(
            num_predators=4, num_prey=8, max_cycles=200, arena_size=80.0, traits=traits
        )
        environment.reset(seed=SEED)
        rng = np.random.default_rng(SEED)
        peak = 0.0
        clipped = 0
        while environment.agents:
            observations, _, _, _, _ = environment.step(
                {
                    agent_id: rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
                    for agent_id in environment.agents
                }
            )
            for vector in observations.values():
                reading = float(np.abs(vector[slots]).max())
                peak = max(peak, reading)
                clipped += int(reading >= 1.0)
        assert clipped == 0, f"{tag}: {clipped} motion channels reached the clip"
        assert peak < 1.0, f"{tag}: saturated at {peak}"
        assert peak > 0.05, f"{tag}: peaked at only {peak}, so the channel is wasted"
        environment.close()


def _motion_slots() -> np.ndarray:
    """Return the observation indices of the eight closing and eight crossing fields."""
    from scripts.m6_intent_report import _motion_slots as slots

    found = slots()
    assert found.size == 2 * 2 * obs.NEIGHBORS_PER_TEAM
    return found


def test_the_frozen_column_predates_the_width_change() -> None:
    """The frozen module and this build disagree about the width, and must.

    That disagreement is the module's whole reason for existing: the Milestone 5 arms
    were measured at 120 and cannot be loaded at 136, so if these two ever agreed it
    would mean either that the width change never landed or that somebody regenerated a
    file whose inputs no longer exist. The build has since moved on again -- Milestone
    8.1 appended an identity one-hot and Milestone 9 widened the density block again and
    appended three reproduction floats, so this build is 155 wide -- the gap is now
    three width changes and the module is three milestones unrepeatable. All of them are
    pinned, and the arithmetic rather than the literals: the density term carries
    Milestone 6's two extra neighbour fields **and** Milestone 9's sex field, because
    both widened the same block, and the two appended terms are ``IDENTITY_DIM`` and
    ``REPRO_DIM``.
    """
    from scripts.m6_frozen_m5 import FROZEN

    assert obs.OBS_DIM == 155
    assert obs.NEIGHBOR_FIELDS == 6
    assert FROZEN["observation width"] == 120
    assert FROZEN["fields per neighbour"] == 3
    assert FROZEN["observation width"] != obs.OBS_DIM
    fields = obs.NEIGHBOR_FIELDS - int(FROZEN["fields per neighbour"])
    widened = 2 * obs.NEIGHBORS_PER_TEAM * fields
    assert (
        FROZEN["observation width"] + widened + obs.IDENTITY_DIM + obs.REPRO_DIM
        == obs.OBS_DIM
    )


def test_every_milestone_5_checkpoint_is_now_refused_by_name() -> None:
    """The arms the frozen column came from can no longer be read at all.

    Not a hypothetical: the actual checkpoints on disk, refused by
    ``run_loader._check_widths`` with a message naming both widths. This is the cost of
    M6.1 stated as a test, and it is why M6.2 was measured first.
    """

    from src.visualization.run_loader import RunConfigError, load_team_policies

    runs = [
        fixtures.arm("m3d_cost_c000"),
        fixtures.arm("m5_hare_fast"),
        fixtures.arm("m5_hare_fasthide"),
    ]
    # All three are committed fixtures, so every one is checked every time. The
    # skip this replaced would have passed the test on a machine holding none of
    # them, which is now impossible rather than merely unlikely.
    for run in runs:
        with pytest.raises(RunConfigError, match="120-wide observation"):
            load_team_policies(run)
        with pytest.raises(RunConfigError, match=f"this build uses {obs.OBS_DIM}"):
            load_team_policies(run)


def test_two_agents_at_the_same_point_do_not_produce_a_nan() -> None:
    """The line of sight can be degenerate, and a nan in an observation is silent ruin.

    Contact resolution keeps two live agents about ``2 * AGENT_RADIUS`` apart, so the
    arena does not produce a zero separation on its own -- but the motion channels
    divide by the range, a division by zero yields nan rather than an error, and a nan
    observation propagates through the network into every gradient without anything
    being raised. :data:`~src.envs.observation.MIN_SIGHT_LINE` is that guard, and this
    is the input that shows it is load-bearing: with the guard removed both channels
    read nan and the observation leaves its own space.
    """
    vector = _pair((100.0, 100.0), (100.0, 100.0), (-6.0, 4.0))
    assert np.isfinite(vector).all()
    fields = _ally_slot(vector, 0)
    assert fields[CLOSING] == 0.0
    assert fields[CROSSING] == 0.0
    # The batched path too, which does the same division on a wide array.
    environment = ApexMatrixEnv(
        num_predators=2, num_prey=1, num_obstacles=0, num_food=0, max_cycles=8
    )
    environment.reset(seed=SEED)
    world = environment.world
    for agent_id in ("predator_0", "predator_1"):
        world.agents[agent_id].position[:] = (50.0, 50.0)
        world.agents[agent_id].velocity[:] = (3.0, -2.0)
    world.agents["predator_1"].velocity[:] = (-3.0, 2.0)
    batched = obs.build_observations(world, list(environment.agents))
    for agent_id, observation in batched.items():
        assert np.isfinite(observation).all(), agent_id
        assert environment.observation_space(agent_id).contains(observation), agent_id


def test_the_per_draw_control_reads_the_counter_it_was_asked_for(monkeypatch) -> None:
    """``control_by_draw`` must honour its counter arguments, and once it did not.

    Milestone 4 wrote it for Predator-Predator separation and Milestone 6 generalized
    it to any counter pair. The generalization landed in the signature and the
    docstring and **not in the body**, so every call returned separation metres
    whatever it was asked for -- and the encirclement table printed a control spread of
    1.27 (metres of separation) where the true figure is 7.49 (degrees of pair spread),
    a 6x understatement of the control's own noise, under a column heading that named
    the right quantity. Nothing in the report could have shown it: both numbers are
    plausible and the verdict happened not to turn on it.

    A share is in ``[0, 1]`` and a separation is tens of metres, so asking for the share
    and getting a separation is caught by the range alone.
    """

    from scripts import m4_time_report

    run = fixtures.arm("m6_intent")
    # One layout and two draws: the point is which counter is read, not the estimate.
    monkeypatch.setattr(m4_time_report, "EVAL_SEEDS", range(900_000, 900_001))
    monkeypatch.setattr(m4_time_report, "CONTROL_DRAWS", 2)
    level = {"runs": [str(run).replace("\\", "/")]}

    shares, pooled = m4_time_report.control_by_draw(
        level, "encircle_wide", "encircle_pairs"
    )
    assert len(shares) == 2
    for share in shares:
        assert 0.0 < share < 1.0, shares
    assert pooled["encircle_pairs"] > 0.0

    degrees, _ = m4_time_report.control_by_draw(
        level, "encircle_spread_sum", "encircle_pairs"
    )
    for value in degrees:
        assert 40.0 < value < 140.0, degrees
    # And the default pair still reads separation in metres, which is M4's own call.
    metres, _ = m4_time_report.control_by_draw(level)
    for value in metres:
        assert 10.0 < value < 80.0, metres
