"""Milestone 5: per-team top speed, and a hare-style freeze to hide.

Four coordination traits have been built and none
produced packing, and the traits ledger says why: a lone Predator can catch a Prey in
open ground, so every mechanism so far was added on top of a solved solo problem.

**Two tests here exist because the milestone's stated premises were wrong, and they
are the most valuable things in this file.** Those premises were that ``MAX_SPEED``
is the only speed constant and that prey at 1.25x of it is a sensible asymmetry.
Neither holds: the thrust/drag integrator converges to 16.0 m/s, which is above the
12.0 cruise ceiling and **below** the 19.2 sprint one, so the sprint ceiling has
never bound anything and a pair at 12.0/15.0 would leave both teams topping out at
the same 16.0 -- an asymmetry of exactly zero in the regime a chase happens in.
``test_a_ceiling_above_the_drag_limit_buys_no_speed_at_all`` is that fact, pinned, so
the correction cannot be quietly undone.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.m3d_cost_sweep import (
    HARE_PREDATOR_SPEED,
    HARE_PREY_RATIO,
    HARE_PREY_SPEED,
    PARAMETERS,
)
from src.algorithms.mappo import TrainerConfig
from src.envs import observation as obs
from src.envs.core_env import (
    DRAG_LIMITED_SPEED,
    MOVING_SPEED_EPS,
    STRIKE_RANGE,
    ApexMatrixEnv,
    TraitConfig,
)
from src.envs.observation import (
    MAX_RAY_RANGE,
    MAX_SPEED,
    SPRINT_MULTIPLIER,
    EntityType,
    build_observation,
    build_observations,
    cast_rays,
    collect_occluders,
    frozen_prey,
)
from src.visualization.run_loader import RunConfigError, resolve_traits_config
from tests import fixtures

SEED = 11
SPRINT = np.array([1.0, 0.0, 1.0, -1.0], dtype=np.float32)
CRUISE = np.array([1.0, 0.0, -1.0, -1.0], dtype=np.float32)
# The pair originally specified: prey 1.25x a predator left at 12.0. Kept as
# the counter-example rather than deleted, because "1.25x is a sensible asymmetry" is a
# premise and the evidence against it has to stay runnable.
ORDERED_PAIR = TraitConfig(
    predator_max_speed=MAX_SPEED, prey_max_speed=MAX_SPEED * HARE_PREY_RATIO
)
ARM_PAIR = TraitConfig(
    predator_max_speed=HARE_PREDATOR_SPEED, prey_max_speed=HARE_PREY_SPEED
)
HIDING = TraitConfig(prey_freeze_hiding=True)


def _one_of_each(traits: TraitConfig | None = None) -> ApexMatrixEnv:
    """Return an empty arena holding one Predator and one Prey, far apart."""
    environment = ApexMatrixEnv(
        num_predators=1,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=4096,
        arena_size=400.0,
        traits=traits,
    )
    environment.reset(seed=SEED)
    world = environment.world
    world.agents["predator_0"].position[:] = (40.0, 40.0)
    world.agents["prey_0"].position[:] = (40.0, 360.0)
    for agent_id in ("predator_0", "prey_0"):
        world.agents[agent_id].velocity[:] = 0.0
        world.agents[agent_id].orientation = 0.0
    return environment


def _terminal_speeds(
    traits: TraitConfig | None, action: np.ndarray
) -> dict[str, float]:
    """Return the speed each team settles at holding ``action`` for 200 steps.

    Long enough to reach the fixed point of the integrator from a standing start, in an
    arena wide enough that neither agent meets a wall: the clamp zeroes velocity, which
    would report a wall rather than a ceiling.

    Stamina, energy and health are all held full between steps, and every one of them
    has to be: the exhaustion ramp, starvation and the wound ramp each scale thrust, so
    an agent left to run for 200 steps with nothing to eat settles at 7.80 m/s and the
    measurement would be of starvation rather than of a speed ceiling.
    """
    environment = _one_of_each(traits)
    for _ in range(200):
        environment.step({"predator_0": action, "prey_0": action})
        environment.world.stamina[:] = obs.MAX_STAMINA
        environment.world.energy[:] = obs.MAX_ENERGY
        environment.world.health[:] = obs.MAX_HEALTH
    world = environment.world
    return {
        "predator": float(np.hypot(*world.agents["predator_0"].velocity)),
        "prey": float(np.hypot(*world.agents["prey_0"].velocity)),
    }


# --- The two stated premises, both of them wrong -----------------------------


def test_the_drag_limit_and_not_the_ceiling_is_what_a_sprint_reaches() -> None:
    """``MAX_SPEED`` is not the only speed constant, and the sprint ceiling is unused.

    ``THRUST_ACCEL`` against ``LINEAR_DRAG`` fixes the speed the integrator converges to
    at full thrust, and it lands **between** the two shipped ceilings. That is the fact
    the whole milestone had to be designed around: a sprinting agent is limited by drag,
    not by its ceiling, so raising the ceiling buys it nothing.
    """
    assert DRAG_LIMITED_SPEED == pytest.approx(16.0, abs=1e-6)
    assert MAX_SPEED < DRAG_LIMITED_SPEED < SPRINT_MULTIPLIER * MAX_SPEED

    measured = _terminal_speeds(None, SPRINT)
    for team, speed in measured.items():
        assert speed == pytest.approx(DRAG_LIMITED_SPEED, rel=1e-3), team
    # The cruise ceiling *is* reached, so the arena is not simply too slow to touch
    # either of them -- which is what would make this test vacuous.
    for team, speed in _terminal_speeds(None, CRUISE).items():
        assert speed == pytest.approx(MAX_SPEED, rel=1e-3), team


def test_a_ceiling_above_the_drag_limit_buys_no_speed_at_all() -> None:
    """The order's literal 12.0/15.0 pair is an asymmetry of exactly zero under sprint.

    Both sprint ceilings -- 19.2 and 24.0 -- sit above the drag limit, so both teams top
    out at 16.0 m/s and the treatment cannot touch a full-effort chase. This is why the
    arms move the pair down rather than the prey up.
    """
    ordered = _terminal_speeds(ORDERED_PAIR, SPRINT)
    assert ordered["prey"] == pytest.approx(ordered["predator"], rel=1e-6)
    assert ordered["prey"] == pytest.approx(DRAG_LIMITED_SPEED, rel=1e-3)
    # Identical to the reference arena, which is the sharper statement: the treatment
    # changes nothing a sprinting agent can measure.
    reference = _terminal_speeds(None, SPRINT)
    assert ordered["predator"] == pytest.approx(reference["predator"], rel=1e-6)
    assert ordered["prey"] == pytest.approx(reference["prey"], rel=1e-6)
    # While cruising it does bite, which makes the failure specific rather than
    # "nothing happens": the asymmetry exists only where nobody is trying.
    cruising = _terminal_speeds(ORDERED_PAIR, CRUISE)
    assert cruising["prey"] > cruising["predator"]


def test_the_arms_speed_pair_keeps_the_ratio_in_both_regimes() -> None:
    """At 8.0 and 10.0 the 1.25x ratio is real while cruising and while sprinting.

    The 1.25x ratio is the original; only its placement is a correction. Both sprint
    ceilings are at or below the drag limit, so both bind.
    """
    assert HARE_PREY_SPEED == pytest.approx(HARE_PREY_RATIO * HARE_PREDATOR_SPEED)
    assert SPRINT_MULTIPLIER * HARE_PREY_SPEED <= DRAG_LIMITED_SPEED + 1e-6
    for action in (CRUISE, SPRINT):
        measured = _terminal_speeds(ARM_PAIR, action)
        assert measured["prey"] / measured["predator"] == pytest.approx(
            HARE_PREY_RATIO, rel=2e-3
        ), action.tolist()
    # And the cost, as a measurement: the Prey team's achievable top speed is unchanged
    # from the reference and the whole asymmetry is the Predator's handicap.
    reference = _terminal_speeds(None, SPRINT)
    arm = _terminal_speeds(ARM_PAIR, SPRINT)
    assert arm["prey"] == pytest.approx(reference["prey"], rel=2e-3)
    assert arm["predator"] < 0.85 * reference["predator"]


# --- The observation normalizer, where saturation has bitten once already -----


def test_the_velocity_channel_is_normalized_by_the_agents_own_top_speed() -> None:
    """Each agent reads its speed as a fraction of its own ceiling, not a global one.

    With the ceiling per team, one global normalizer means a fast Prey's channel
    saturates while a slow Predator's is confined to part of its range -- the defect
    already seen once, normalizing by the cruise cap while sprinting agents ran past
    it. Both agents here run flat out, so both should read close to 1.0 despite
    topping out at 12.8 and 16.0 m/s; under a global normalizer they would read
    0.667 and 0.833.
    """
    environment = _one_of_each(ARM_PAIR)
    observations: dict = {}
    for _ in range(200):
        observations, _, _, _, _ = environment.step(
            {"predator_0": SPRINT, "prey_0": SPRINT}
        )
        environment.world.stamina[:] = obs.MAX_STAMINA
        environment.world.energy[:] = obs.MAX_ENERGY
        environment.world.health[:] = obs.MAX_HEALTH

    world = environment.world
    for agent_id in ("predator_0", "prey_0"):
        row = world.agent_index[agent_id]
        speed = float(np.hypot(*world.velocities[row]))
        channels = observations[agent_id][:2]
        assert float(np.hypot(*channels)) == pytest.approx(
            speed / float(world.sprint_speed[row]), rel=1e-5
        ), agent_id
        assert 0.99 <= float(np.hypot(*channels)) <= 1.0, agent_id
    # The two agents are genuinely at different speeds, so the readings agreeing is a
    # statement about the normalizer rather than about the arena being symmetric.
    predator_row = world.agent_index["predator_0"]
    prey_row = world.agent_index["prey_0"]
    assert float(np.hypot(*world.velocities[prey_row])) > 1.2 * float(
        np.hypot(*world.velocities[predator_row])
    )
    assert float(world.sprint_speed[prey_row]) != float(
        world.sprint_speed[predator_row]
    )


def test_two_speeds_stay_two_readings_under_a_per_team_ceiling() -> None:
    """Saturation means a BAND of distinct speeds collapsing to one reading. It cannot.

    This is that saturation defect stated precisely. It was normalizing by the cruise
    ceiling while sprinting agents ran past it, so every speed from 12.0 m/s up read 1.0
    and the sprint channel was invisible in its own effect. What rules it out is that
    the normalizer is each row's own **sprint** ceiling, which the cap enforces every
    physics tick -- so the reading is a strictly increasing function of speed over the
    whole reachable range.

    Measured as the thing itself: one agent sprinting and one cruising, same team, same
    arena. Their readings must differ. Under that mutation both are clipped to 1.0 and
    the two speeds become one reading, at every arm's traits.

    Stated rather than hidden: on the arms' 8.0/10.0 pair a Predator's achievable top
    speed **equals** its sprint ceiling, so a sprinter running along an axis reads
    exactly 1.0. That is the top of the range, not a collapse -- the map ``v -> v/cap``
    is injective on the disc of radius ``cap`` and the clip removes nothing.
    """
    for tag, traits in (
        ("reference", TraitConfig()),
        ("fast", ARM_PAIR),
    ):
        environment = ApexMatrixEnv(
            num_predators=2,
            num_prey=0,
            num_obstacles=0,
            num_food=0,
            max_cycles=4096,
            arena_size=400.0,
            traits=traits,
        )
        environment.reset(seed=SEED)
        world = environment.world
        for index, agent_id in enumerate(("predator_0", "predator_1")):
            world.agents[agent_id].position[:] = (40.0, 100.0 + 100.0 * index)
            world.agents[agent_id].orientation = 0.0
            world.agents[agent_id].velocity[:] = 0.0
        observations: dict = {}
        for _ in range(200):
            observations, _, _, _, _ = environment.step(
                {"predator_0": SPRINT, "predator_1": CRUISE}
            )
            world.stamina[:] = obs.MAX_STAMINA
            world.energy[:] = obs.MAX_ENERGY
            world.health[:] = obs.MAX_HEALTH
        sprinter = float(observations["predator_0"][0])
        cruiser = float(observations["predator_1"][0])
        assert sprinter > cruiser + 0.05, f"{tag}: {sprinter} against {cruiser}"
        assert cruiser < 1.0 - 1e-6, f"{tag}: the cruiser is already at the clip"
        assert sprinter <= 1.0 + 1e-6, f"{tag}: {sprinter} is outside the bound"
        # The sprinter is genuinely faster in metres too, so the readings differing is
        # a statement about the normalizer and not about the arena.
        speeds = [
            float(np.hypot(*world.agents[agent_id].velocity))
            for agent_id in ("predator_0", "predator_1")
        ]
        assert speeds[0] > speeds[1] + 1.0, tag
        assert speeds[0] <= float(world.sprint_speed[0]) + 1e-4, tag
        environment.close()


def test_no_velocity_channel_reaches_the_clip_in_a_real_rollout() -> None:
    """And in practice the clip is never engaged at all, at any arm's traits.

    The bound above is structural; this is the measurement beside it. A channel at the
    clip needs an agent at exactly its ceiling on exactly one axis, which a policy does
    not produce -- so the count is zero and the peak is well inside the range.
    """
    for tag, traits in (
        ("reference", TraitConfig()),
        ("fast", ARM_PAIR),
        ("hide", HIDING),
    ):
        environment = ApexMatrixEnv(
            num_predators=4, num_prey=8, max_cycles=200, arena_size=80.0, traits=traits
        )
        environment.reset(seed=SEED)
        rng = np.random.default_rng(SEED)
        worst = {"predator": 0.0, "prey": 0.0}
        clipped = 0
        while environment.agents:
            actions = {
                agent_id: rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
                for agent_id in environment.agents
            }
            observations, _, _, _, _ = environment.step(actions)
            for agent_id, vector in observations.items():
                team = "predator" if agent_id.startswith("predator") else "prey"
                reading = float(np.abs(vector[:2]).max())
                worst[team] = max(worst[team], reading)
                clipped += int(reading >= 1.0)
        assert clipped == 0, f"{tag}: {clipped} velocity channels reached the clip"
        for team, reading in worst.items():
            assert reading < 1.0, f"{tag}/{team} saturated at {reading}"
            # Not vacuously small either: a normalizer ten times too large would also
            # never clip, and would throw the channel's resolution away.
            assert reading > 0.05, f"{tag}/{team} peaked at only {reading}"


# --- Freeze to hide -----------------------------------------------------------


def _sight_line(traits: TraitConfig, gap: float, prey_speed: float) -> ApexMatrixEnv:
    """Return an arena with one Prey ``gap`` metres straight ahead of one Predator."""
    environment = ApexMatrixEnv(
        num_predators=2,
        num_prey=2,
        num_obstacles=0,
        num_food=0,
        max_cycles=16,
        arena_size=200.0,
        traits=traits,
    )
    environment.reset(seed=SEED)
    world = environment.world
    # The second of each team is parked far away and out of every beam, so the world
    # holds the full roster while only the pair under test is in sight.
    for agent_id, position in (
        ("predator_0", (20.0, 100.0)),
        ("prey_0", (20.0 + gap, 100.0)),
        ("predator_1", (180.0, 20.0)),
        ("prey_1", (180.0, 30.0)),
    ):
        world.agents[agent_id].position[:] = position
        world.agents[agent_id].orientation = 0.0
        world.agents[agent_id].velocity[:] = 0.0
    # Along +y, so it never enters a beam pointing along +x from the pair.
    world.agents["prey_0"].velocity[:] = (0.0, prey_speed)
    return environment


def _sees_prey(environment: ApexMatrixEnv, agent_id: str) -> bool:
    """Return whether ``agent_id``'s forward beam resolves a Prey."""
    world = environment.world
    row = world.agent_index[agent_id]
    occluders = collect_occluders(world)
    traits = environment.traits
    _, one_hot = cast_rays(
        world.positions[row],
        float(world.orientations[row]),
        occluders,
        exclude_row=occluders.agent_rows.get(agent_id),
        hide_beyond=(
            traits.flush_distance
            if traits.prey_freeze_hiding and bool(world.is_predator[row])
            else None
        ),
    )
    return bool(one_hot[0, int(EntityType.PREY) - 1])


def test_a_frozen_prey_drops_out_of_predator_beams_beyond_the_flush_distance() -> None:
    """Still and far is unseen; still and close is seen; moving and far is seen.

    All three cases are needed. Without the second the rule is absolute invisibility,
    which the design rules out by name; without the third it is not a *freeze* rule
    at all but a range cut.
    """
    far, near = 25.0, 8.0
    assert near < HIDING.flush_distance < far
    still, moving = 0.5 * MOVING_SPEED_EPS, 2.0 * MOVING_SPEED_EPS

    assert not _sees_prey(_sight_line(HIDING, far, still), "predator_0")
    assert _sees_prey(_sight_line(HIDING, near, still), "predator_0")
    assert _sees_prey(_sight_line(HIDING, far, moving), "predator_0")
    # And with the trait off, the same still-and-far Prey is in plain sight, so the
    # three readings above are the rule rather than the geometry.
    assert _sees_prey(_sight_line(TraitConfig(), far, still), "predator_0")


def test_the_hiding_predicate_is_the_metabolic_resting_threshold() -> None:
    """Concealment keys on ``MOVING_SPEED_EPS`` itself, which is what prices the trade.

    A Prey slow enough to be concealed is exactly a Prey slow enough to be charged the
    resting rate, so hiding and resting are one decision and the trade-off cannot be
    had for free. A second threshold picked here would break that, and the 5x gap
    between ``MOVING_SPEED_EPS`` and the 0.5 m/s the diagnostics call "stalled" is how
    much room a mistake has to hide in.
    """
    far = 25.0
    for speed, concealed in (
        (0.0, True),
        (MOVING_SPEED_EPS * 0.9, True),
        (MOVING_SPEED_EPS, True),
        (MOVING_SPEED_EPS * 1.1, False),
        (0.4, False),
    ):
        environment = _sight_line(HIDING, far, speed)
        row = environment.world.agent_index["prey_0"]
        assert bool(frozen_prey(environment.world)[row]) is concealed, speed
        assert _sees_prey(environment, "predator_0") is not concealed, speed


def test_hiding_takes_a_prey_from_predators_only() -> None:
    """Prey still see each other while frozen, and Predators still see each other.

    Only the Prey occluder columns are ever concealed and only a Predator's beams ever
    drop one, so a rule applied to the wrong observer -- or to every observer -- fails
    here rather than in a table three hours later.
    """
    environment = _sight_line(HIDING, 25.0, 0.0)
    world = environment.world
    # A frozen Prey 25 m ahead of another Prey is still there.
    world.agents["prey_1"].position[:] = (20.0, 100.0)
    world.agents["prey_1"].orientation = 0.0
    world.agents["prey_1"].velocity[:] = 0.0
    assert _sees_prey(environment, "prey_1")
    assert not _sees_prey(environment, "predator_0")
    # A motionless Predator is not concealed from anybody: the predicate is Prey-only.
    world.agents["predator_1"].position[:] = (20.0 + 25.0, 100.0)
    hidden_rows = frozen_prey(world)
    assert not bool(hidden_rows[world.agent_index["predator_1"]])
    assert bool(hidden_rows[world.agent_index["prey_0"]])


def test_a_concealed_prey_does_not_block_the_beam_behind_it() -> None:
    """The beam passes through what the Predator cannot see and resolves what is behind.

    Stopping the beam on a concealed Prey would leave a Predator reading a distance to
    something it was told it cannot see, which is worse than either seeing or not
    seeing it.
    """
    environment = _sight_line(HIDING, 25.0, 0.0)
    world = environment.world
    # An obstacle-free arena, so a second Prey parked further along the same beam is
    # the only thing behind the concealed one.
    world.agents["prey_1"].position[:] = (20.0 + 40.0, 100.0)
    world.agents["prey_1"].orientation = 0.0
    world.agents["prey_1"].velocity[:] = (0.0, 1.0)

    row = world.agent_index["predator_0"]
    occluders = collect_occluders(world)
    distances, one_hot = cast_rays(
        world.positions[row],
        0.0,
        occluders,
        exclude_row=occluders.agent_rows.get("predator_0"),
        hide_beyond=HIDING.flush_distance,
    )
    assert bool(one_hot[0, int(EntityType.PREY) - 1])
    # 40 m to the moving one, not 25 m to the concealed one.
    assert float(distances[0]) * MAX_RAY_RANGE == pytest.approx(
        40.0 - obs.AGENT_RADIUS, abs=0.1
    )


def test_the_hiding_rule_agrees_between_both_observation_paths() -> None:
    """The batched pass and the reference builder conceal the same beams.

    The invariant that holds the two paths together, applied to the one thing Milestone
    5 added to them. The batched pass masks a wide ``(agents, beams, occluders)`` array
    and the reference pass masks a narrow one; a rule applied to the wrong axis, or to
    every observer instead of the Predators, agrees with nothing.
    """
    environment = ApexMatrixEnv(
        num_predators=4, num_prey=8, max_cycles=200, arena_size=80.0, traits=HIDING
    )
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    world = environment.world
    concealing_steps = 0
    beams_removed = 0
    rays = slice(obs.SELF_STATE_DIM, obs.SELF_STATE_DIM + obs.RAYCAST_DIM)
    for _ in range(30):
        environment.step(
            {
                agent_id: rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
                for agent_id in environment.agents
            }
        )
        if not environment.agents:
            break
        concealing_steps += int(collect_occluders(world).concealing())
        batched = build_observations(world, environment.agents)
        for agent_id in environment.agents:
            reference = build_observation(agent_id, world)
            # Types exactly: a concealed beam resolves a different entity class, and a
            # categorical disagreement is not a tolerance question.
            np.testing.assert_array_equal(
                batched[agent_id][rays][obs.NUM_BEAMS :],
                reference[rays][obs.NUM_BEAMS :],
                err_msg=agent_id,
            )
            # Distances at a tolerance far tighter than a concealment: dropping an
            # occluder moves a beam by metres, i.e. by 0.01 or more once normalized by
            # the 60 m range, while the two paths' float noise is ~1e-4.
            deviation = float(
                np.abs(
                    batched[agent_id][rays][: obs.NUM_BEAMS]
                    - reference[rays][: obs.NUM_BEAMS]
                ).max()
            )
            assert deviation < 1e-3, (agent_id, deviation)
        # What the rule actually removed, on this same world, with the trait switched
        # off and nothing else touched. This is the half that stops the agreement above
        # from being an agreement between two paths that both did nothing.
        world.traits = TraitConfig()
        try:
            unconcealed = build_observations(world, environment.agents)
        finally:
            world.traits = HIDING
        beams_removed += sum(
            int(
                np.abs(
                    unconcealed[agent_id][rays][obs.NUM_BEAMS :]
                    - batched[agent_id][rays][obs.NUM_BEAMS :]
                ).sum()
            )
            for agent_id in environment.agents
        )
    assert concealing_steps > 0, "no Prey ever froze, so the parity check saw no rule"
    assert beams_removed > 0, (
        "hiding removed no beam anywhere in the rollout, so both paths agreed about a "
        "rule that never fired"
    )


# --- Config, guards and provenance --------------------------------------------


def test_traits_that_immobilise_a_team_or_hide_a_prey_absolutely_are_refused() -> None:
    """The three degeneracy boundaries, and a legal config that is accepted.

    Each of them would leave the suite green and the arm meaningless, which is the class
    of defect ``MetabolismConfig``'s own guards exist for. The acceptance at the end is
    the control: a guard that refused everything would pass the first three assertions.
    """
    for field in ("predator_max_speed", "prey_max_speed"):
        with pytest.raises(ValueError, match=field):
            TraitConfig(**{field: 0.0})
        with pytest.raises(ValueError, match=field):
            TraitConfig(**{field: -1.0})
    with pytest.raises(ValueError, match="STRIKE_RANGE"):
        TraitConfig(flush_distance=STRIKE_RANGE - 0.01)
    with pytest.raises(ValueError, match="MAX_RAY_RANGE"):
        TraitConfig(flush_distance=MAX_RAY_RANGE)
    # The boundaries themselves are legal, and the shipped default sits between them.
    assert TraitConfig(flush_distance=STRIKE_RANGE).flush_distance == STRIKE_RANGE
    assert TraitConfig(flush_distance=MAX_RAY_RANGE - 0.01)
    assert STRIKE_RANGE <= TraitConfig().flush_distance < MAX_RAY_RANGE


def test_the_absent_traits_block_is_the_pre_milestone_5_arena() -> None:
    """Every trait defaults to "off", which is what licenses defaulting an absent block.

    ``resolve_traits_config`` returns the defaults for a run that records no ``traits``
    section, and that is only sound while the defaults describe exactly one arena: the
    one with a single shared ceiling and no hiding, which is what every run in ``runs/``
    was trained in. A trait added later with a default that is not "off" breaks the
    reasoning, and breaks this test with it.
    """
    traits = TraitConfig()
    assert traits.predator_max_speed == MAX_SPEED
    assert traits.prey_max_speed == MAX_SPEED
    assert traits.prey_freeze_hiding is False
    roster = np.array([True, False], dtype=bool)
    np.testing.assert_array_equal(traits.cruise_ceilings(roster), [MAX_SPEED] * 2)
    np.testing.assert_allclose(
        traits.sprint_ceilings(roster), [SPRINT_MULTIPLIER * MAX_SPEED] * 2, rtol=1e-6
    )
    # The reference arm is a committed fixture, so this is unconditional. It was
    # guarded by an on-disk check while the arm lived under the untracked ``runs/``
    # tree; ``fixtures.arm`` raises if it is missing and a committed test asserts
    # it is not, so the guard could only ever have hidden a real absence.
    assert resolve_traits_config(fixtures.arm("m3d_cost_c000")) == traits


def test_a_run_recording_an_incomplete_traits_block_refuses_to_be_replayed(
    tmp_path: Path,
) -> None:
    """A present-but-partial block is refused; an absent one is not. Both, together.

    The asymmetry is the whole design. An absent block describes one arena and there is
    no ambiguity to resolve; a block that is present was written by a build that knew
    about traits, so a field missing from it is a disagreement about what the arena
    contains.
    """
    partial = tmp_path / "partial"
    partial.mkdir()
    block = {"predator_max_speed": 8.0, "prey_freeze_hiding": True}
    (partial / "summary.json").write_text(
        json.dumps({"config": {"traits": block}}), encoding="utf-8"
    )
    with pytest.raises(RunConfigError, match="incomplete traits block"):
        resolve_traits_config(partial)
    with pytest.raises(RunConfigError, match="prey_max_speed"):
        resolve_traits_config(partial)

    absent = tmp_path / "absent"
    absent.mkdir()
    (absent / "summary.json").write_text(
        json.dumps({"config": {"env": {"arena_size": 80.0}}}), encoding="utf-8"
    )
    assert resolve_traits_config(absent) == TraitConfig()

    whole = tmp_path / "whole"
    whole.mkdir()
    block = {
        "predator_max_speed": HARE_PREDATOR_SPEED,
        "prey_max_speed": HARE_PREY_SPEED,
        "prey_freeze_hiding": True,
        "flush_distance": 10.0,
    }
    (whole / "summary.json").write_text(
        json.dumps({"config": {"traits": block}}), encoding="utf-8"
    )
    assert resolve_traits_config(whole).prey_max_speed == HARE_PREY_SPEED


def test_the_traits_section_reaches_the_arena(tmp_path: Path) -> None:
    """Every trait is config rather than a literal, and lands in the world arrays.

    The same guard ``metabolism`` has. Unset fields keep the shipped values rather than
    collapsing to zero, and a mistyped one is an error rather than a silent default.
    """
    path = tmp_path / "override.yaml"
    path.write_text(
        "traits:\n  predator_max_speed: 8.0\n  prey_max_speed: 10.0\n"
        "  prey_freeze_hiding: true\n",
        encoding="utf-8",
    )
    config = TrainerConfig.load(path)
    assert config.traits == TraitConfig(
        predator_max_speed=8.0, prey_max_speed=10.0, prey_freeze_hiding=True
    )
    assert config.traits.flush_distance == TraitConfig().flush_distance

    environment = ApexMatrixEnv(
        num_predators=1, num_prey=1, max_cycles=4, traits=config.traits
    )
    environment.reset(seed=SEED)
    world = environment.world
    np.testing.assert_allclose(world.max_speed, [8.0, 10.0])
    np.testing.assert_allclose(world.sprint_speed, [12.8, 16.0], rtol=1e-6)
    with pytest.raises(ValueError, match="unknown"):
        TrainerConfig.load(_write(tmp_path, "traits:\n  prey_max_sped: 10.0\n"))


def _write(root: Path, body: str) -> Path:
    """Write ``body`` to a throwaway YAML file and return its path."""
    path = root / "typo.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_the_shipped_default_carries_no_traits_block_and_resolves_to_the_defaults():
    """``configs/default.yaml`` must stay traits-free, and still load as the defaults.

    The reference arm is that file trained before traits existed, and Milestone 5 is
    forbidden from retraining it. A ``traits:`` block appearing in the committed default
    would silently make the reference arm a different configuration from the arms it is
    compared against.
    """
    import yaml

    raw = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    assert "traits" not in raw
    assert TrainerConfig.load("configs/default.yaml").traits == TraitConfig()


def test_every_hare_arm_differs_from_its_partner_in_exactly_one_trait() -> None:
    """The staging discipline, as a test rather than as an intention.

    Milestone 3b moved three things at once and could not attribute the outcome. These
    four arms are laid out so that every comparison the report makes moves one trait:
    ``ref -> fast`` is the speed pair alone, while ``fast -> fasthide`` and
    ``ref -> hide`` are the hiding boolean alone. ``fasthide`` against ``hide`` moves
    the speed pair, which is why ``hide`` sits off the axis.
    """
    hare = PARAMETERS["hare"]
    levels = dict(zip((hare.tag(values) for values in hare.levels), hare.levels))
    assert set(levels) == {"ref", "fast", "fasthide", "hide"}

    def differing(left: str, right: str) -> set[str]:
        return {
            field
            for (_, field), a, b in zip(hare.fields_moved, levels[left], levels[right])
            if a != b
        }

    speeds = {"predator_max_speed", "prey_max_speed"}
    assert differing("ref", "fast") == speeds
    assert differing("fasthide", "hide") == speeds
    assert differing("fast", "fasthide") == {"prey_freeze_hiding"}
    assert differing("ref", "hide") == {"prey_freeze_hiding"}
    # Every arm keeps the ratio or keeps the shared ceiling, and no arm moves
    # flush_distance -- it is not a swept field at all, so the two hiding arms differ
    # from their speed-matched partners in exactly one boolean.
    assert "flush_distance" not in {field for _, field in hare.fields_moved}
    for tag, (predator, prey, _) in levels.items():
        assert prey / predator in (1.0, HARE_PREY_RATIO), tag


# --- The report's own gates ---------------------------------------------------


def _level(tag: str, victims: int, multi: int) -> dict:
    """Return a report level holding ``victims`` kills, ``multi`` of them joint."""
    from scripts.tuning_report import behaviour, probe_counts
    from scripts.viewer_behaviour_probe import Probe

    probe = Probe(4, 8)
    probe.episodes = 12
    probe.lengths = [200] * 12
    probe.predator_energy = [50.0] * 4000
    probe.prey_energy = [50.0] * 8000
    probe.killers_within_cycle = [1] * (victims - multi) + [2] * multi
    probe.killers_per_victim = list(probe.killers_within_cycle)
    probe.ready_with_target = [1.0, 0.0] * 100
    probe.ready_without_target = [1.0, 0.0, 0.0] * 200
    read = behaviour(probe_counts(probe), 1.0)
    return {
        "tag": tag,
        "values": (HARE_PREDATOR_SPEED, HARE_PREY_SPEED, False),
        "on axis": True,
        "behaviour": [read, read, read],
        "behaviour pooled": read,
        "behaviour control": read,
        "trained": [{"pred survivors": 1.0}],
    }


def test_the_report_calls_a_thin_arm_degenerate_rather_than_reporting_a_ratio(
    capsys,
) -> None:
    """Below the victim gate the arm is labelled, not quietly given a ratio.

    The failure this prevents is specific to this milestone: making solo hunting fail
    lowers the kill rate, so the joint-kill share ends up computed over a handful of
    victims and its movement is noise. An arm that killed 8 Prey and 2 of them jointly
    reads a share of 0.25, which is the largest number in the experiment and means
    nothing.
    """
    from scripts.m5_hare_report import MIN_VICTIMS, discriminator

    thin = _level("thin", MIN_VICTIMS - 1, 2)
    thick = _level("thick", MIN_VICTIMS + 1, 2)
    discriminator([thin, thick])
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    thin_row = next(line for line in lines if line.strip().startswith("thin"))
    thick_row = next(line for line in lines if line.strip().startswith("thick"))
    assert "DEGENERATE" in thin_row
    assert "DEGENERATE" not in thick_row
    # The victim count is printed beside every share, gate or no gate, so a reader can
    # see the denominator rather than trust the label.
    assert str(MIN_VICTIMS - 1) in thin_row
    assert str(MIN_VICTIMS + 1) in thick_row


def test_the_reports_victim_gate_is_pinned_to_what_one_kill_moves() -> None:
    """The gate is a resolution statement, so it is held to the resolution it buys.

    At the gate, one more co-attacked kill moves ``killers/kill (cyc)`` by 1/victims.
    That figure has to be no larger than the effects this project has measured on the
    column, or the gate is decoration: the whole spread of ``killers/kill (cyc)`` across
    every arm of Milestones 3d and 4 was about 0.05.
    """
    from scripts.m5_hare_report import MIN_VICTIMS

    assert MIN_VICTIMS == 20
    assert 1.0 / MIN_VICTIMS == pytest.approx(0.05)


def _summary(traits: dict | None) -> dict:
    """Return a minimal ``summary.json`` payload the report's reader accepts."""
    phase = {
        "captures": 2.0,
        "predator_starvations": 3.0,
        "prey_starvations": 2.0,
        "predator_survivors": 1.0,
        "prey_survivors": 3.0,
        "grazes": 20.0,
        "predator_return": -1.0,
        "prey_return": 11.0,
        "predator_survivor_energy": 40.0,
        "prey_survivor_energy": 50.0,
        "episode_length": 200.0,
    }
    config: dict = {"env": {"num_predators": 4}}
    if traits is not None:
        config["traits"] = traits
    return {
        "config": config,
        "final_eval": phase,
        "baseline_uniform_random": phase,
        "eval_layout_seeds": list(range(30)),
    }


def test_a_level_with_no_recorded_block_must_be_the_shipped_default(
    tmp_path: Path,
) -> None:
    """An arm filed under a treatment level while recording nothing for it is an error.

    ``read_level`` had to be taught that a run predating a config block is legitimate,
    because Milestone 5's reference arm is exactly that and is forbidden from being
    retrained. The risk in teaching it that is the hole this closes: an absent block
    would otherwise excuse **any** level, so a treatment arm trained by a build that did
    not have traits would be read as the treatment. Absence is only readable as the
    default, so the level has to be the default.
    """
    from scripts.m3d_cost_sweep import Parameter
    from scripts.tuning_report import read_level

    parameter = Parameter(
        key="fake",
        fields_moved=(("traits", "prey_max_speed"),),
        abbreviations=("y",),
        levels=((MAX_SPEED,), (HARE_PREY_SPEED,)),
        default_index=0,
        summary="a stand-in for the hare dial, pointed at a temporary directory",
        run_template=str(tmp_path / "arm_{tag}").replace("\\", "/"),
        experiment_template="fake_{tag}",
    )
    treatment = parameter.levels[1]
    for recorded, expected in (
        ({"prey_max_speed": HARE_PREY_SPEED}, None),
        (None, "records nothing for traits.prey_max_speed"),
        ({"prey_max_speed": MAX_SPEED}, "the level and the run directory disagree"),
    ):
        for seed in (0, 1, 2):
            directory = Path(f"{parameter.run_dir(treatment)}/seed{seed}")
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "summary.json").write_text(
                json.dumps(_summary(recorded)), encoding="utf-8"
            )
        if expected is None:
            assert read_level(parameter, treatment, False)["runs"]
            continue
        with pytest.raises(AssertionError, match=expected):
            read_level(parameter, treatment, False)
