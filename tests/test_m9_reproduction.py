"""Milestone 9: sex, mating, gestation, birth, and a population that changes.

Every earlier milestone moved a reward, a sensor or a rate inside a fixed roster over a
bounded episode. This one changes the **unit of selection**, so the tests here are
mostly about two properties that nothing before needed:

* **The pre-Milestone-9 arena is reproduced exactly by the defaults.** Not
  approximately, and not "within seed noise": a full episode is bit-identical, which
  ``test_reproduction_disabled_reproduces_the_frozen_pre_milestone_9_episode`` pins
  against a fingerprint taken while the previous build could still be run.
* **A dormant roster row, a dead row and a newborn are exactly the three things they
  are supposed to be.** A dormant row must be indistinguishable from a dead one to
  every observer, a newborn must be indistinguishable from a spawned agent in every
  path that touches it, and a slot must never hold two agents in one episode.

The observation tests are here for the reason Milestone 3b was voided: a mechanic whose
state is absent from the observation cannot be learned, and "reproduction did not
happen" would then be a statement about unobservable information rather than about
reproduction. Both directions are checked -- a neighbour's sex and the agent's own
pregnancy -- because reproduction needs both and each has its own failure mode.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.agents.actor_critic import OBS_DIM
from src.envs import observation as obs
from src.envs.core_env import (
    DRAG_LIMITED_SPEED,
    CarcassConfig,
    MetabolismConfig,
    FRAME_SKIP,
    TRIGGER_THRESHOLD,
    ApexMatrixEnv,
    ReproductionCounters,
)
from src.envs.observation import (
    MAX_ENERGY,
    MAX_HEALTH,
    MAX_STAMINA,
    NEVER_STRUCK,
    PREDATOR,
    PREY,
    SEX_FEMALE,
    SEX_MALE,
    SEX_NONE,
    IdentityConfig,
    ReproductionConfig,
    TraitConfig,
    build_observation,
    build_observations,
    collect_occluders,
)
from src.envs.rewards import CAPTURE_REWARD, OFFSPRING_REWARD, RewardEvents
from tests import fixtures

SEED = 4242
# A roster with room in it: the live population doubled, so every living agent has one
# dormant slot and the cap is reachable rather than notional. Identity is OFF, and that
# is forced rather than chosen -- see
# ``test_the_identity_one_hot_cannot_encode_a_reproduction_roster``.
ARM = ReproductionConfig(enabled=True, extra_predator_slots=4, extra_prey_slots=8)


def _arm(**overrides) -> ReproductionConfig:
    """Return :data:`ARM` with the named fields replaced, so a test states only what
    it changes.
    """
    values = {entry.name: getattr(ARM, entry.name) for entry in fields(ARM)}
    values.update(overrides)
    return ReproductionConfig(**values)


def _env(reproduction: ReproductionConfig | None = None, **kwargs) -> ApexMatrixEnv:
    """Build the default arena, with reproduction and identity resolved together."""
    reproduction = ARM if reproduction is None else reproduction
    visible = (
        reproduction.extra_predator_slots == 0 and reproduction.extra_prey_slots == 0
    )
    settings = dict(
        num_predators=4,
        num_prey=8,
        num_obstacles=6,
        num_food=14,
        max_cycles=200,
        arena_size=80.0,
    )
    settings.update(kwargs)
    return ApexMatrixEnv(
        reproduction=reproduction,
        identity=IdentityConfig(visible=visible),
        **settings,
    )


def _pair_up(env: ApexMatrixEnv, team: str) -> tuple[int, int]:
    """Move one male of ``team`` onto one female of it, and return ``(female, male)``.

    The mating predicate is proximity, so this is what makes it fire on demand. Both are
    put on full energy and off cooldown, because the test that wants a mating should not
    also be a test of whether they had eaten.
    """
    world = env.world
    rows = world.team_rows(team)
    females = rows[world.sex[rows] == SEX_FEMALE]
    males = rows[world.sex[rows] == SEX_MALE]
    assert females.size and males.size, f"{team} is single-sexed on this seed"
    female, male = int(females[0]), int(males[0])
    world.positions[male] = world.positions[female]
    world.energy[[female, male]] = MAX_ENERGY
    world.mating_cooldown[[female, male]] = 0
    return female, male


def _rest(env: ApexMatrixEnv) -> dict:
    """Return a zero action for every live agent: no thrust, no turn, no trigger."""
    return {agent_id: np.zeros(4, dtype=np.float32) for agent_id in env.agents}


def _run(env: ApexMatrixEnv, steps: int, actions=None) -> dict:
    """Step ``env`` up to ``steps`` times, holding the population fed so it survives.

    Energy is topped up every step on purpose. Reproduction needs fed agents, and an
    arena where everything starves before it can mate would make every test here a test
    of the metabolism.
    """
    observations: dict = {}
    for _ in range(steps):
        if not env.agents:
            break
        env.world.energy[env.world.alive] = MAX_ENERGY
        observations, *_ = env.step((actions or _rest)(env))
    return observations


# --- The defaults are the retired arena --------------------------------------


def test_the_absent_reproduction_block_is_the_pre_milestone_9_arena() -> None:
    """``ReproductionConfig()`` describes the arena as it stood before Milestone 9.

    The same argument ``TraitConfig`` and ``CarcassConfig`` rest on, and the reason
    ``resolve_reproduction_config`` may resolve an absent block to the defaults instead
    of refusing it: every run in ``runs/`` predates sex, dormant roster rows and
    pregnancy, and this is exactly that arena. The claim holds only while these values
    stay pinned, which is what this test is.

    Note that ``enabled`` False is doing the load-bearing work here and the two slot
    counts are belt and braces: even an enabled arena with no extra slots has nothing
    that can be born, because every birth fails at a full roster.
    """
    default = ReproductionConfig()
    assert default.enabled is False
    assert default.extra_predator_slots == 0
    assert default.extra_prey_slots == 0
    assert default.offspring_credit is False
    assert default.female_ratio == 0.5

    environment = _env(reproduction=default)
    environment.reset(seed=SEED)
    world = environment.world
    assert len(environment.possible_agents) == 12
    assert environment.agents == environment.possible_agents
    assert world.alive.all()
    assert not world.dormant.any()
    assert world.spawned.all()
    # No sex is assigned at all, so the sex field of every density slot and every
    # reproduction float reads the same 0.0 an absent neighbour reads.
    np.testing.assert_array_equal(world.sex, np.zeros(12, dtype=np.float32))
    assert not world.pregnant.any()
    # And the pregnancy multiplier is exactly one, so multiplying by it cannot move a
    # single float. ``== 1.0`` rather than ``approx``: this is the whole basis of the
    # bit-identical claim below.
    assert (environment._pregnancy_authority() == 1.0).all()


# The digest of one whole default-arena episode, measured on commit b710e0f -- the
# build immediately before Milestone 9 -- and reproduced by this build.
#
# It covers every position, velocity, health, energy, stamina and alive flag of all 12
# roster rows on all 186 steps, every reward, both food arrays, the seeded layout, and
# the first 88 floats of every observation (self state and raycast, the two blocks
# Milestone 9 does not move). 191 is the number of records, so a shorter or longer
# episode fails on the length before the hash is even reached.
#
# **This is the only form of the "defaults reproduce the retired arena" claim that is
# worth anything**, and it is a fingerprint rather than a property because the previous
# build can no longer be run against this one: Milestone 9 retired every checkpoint on
# width, exactly as Milestones 3c, 6.1 and 8.1 did. Taken while it still could be, which
# is the ``scripts/m6_frozen_m5.py`` discipline applied to the arena instead of to a
# result.
PRE_M9_EPISODE = "191:26d3351ecdaaba949eedc69f415c96fecbeca038228458f8c7a666b39f24651e"


def _default_episode_fingerprint() -> str:
    """Return the digest of one scripted episode of the shipped default arena.

    Actions come from one generator per roster **slot** rather than one for the whole
    arena, so the action stream an agent sees does not depend on how many agents are
    alive. Without that the trace would diverge for a reason that has nothing to do with
    the treatment the moment anything died at a different step.
    """
    environment = ApexMatrixEnv(
        num_predators=4,
        num_prey=8,
        num_obstacles=6,
        num_food=14,
        max_cycles=200,
        arena_size=80.0,
    )
    observations, _ = environment.reset(seed=SEED)
    world = environment.world
    streams = {
        agent_id: np.random.default_rng(slot)
        for slot, agent_id in enumerate(environment.possible_agents)
    }
    trace: list = [
        world.obstacle_positions.tolist(),
        world.food_positions.tolist(),
        world.positions.tolist(),
        world.orientations.tolist(),
        {a: v[:88].tolist() for a, v in observations.items()},
    ]
    while environment.agents:
        actions = {
            agent_id: streams[agent_id].uniform(-1.0, 1.0, 4).astype(np.float32)
            for agent_id in environment.agents
        }
        observations, rewards, _, _, _ = environment.step(actions)
        trace.append(
            [
                world.positions.tolist(),
                world.velocities.tolist(),
                world.health.tolist(),
                world.energy.tolist(),
                world.stamina.tolist(),
                world.alive.tolist(),
                world.food_positions.tolist(),
                world.food_active.tolist(),
                rewards,
                {a: v[:88].tolist() for a, v in observations.items()},
            ]
        )
    payload = json.dumps(trace, sort_keys=True).encode("utf-8")
    return f"{len(trace)}:{hashlib.sha256(payload).hexdigest()}"


def test_reproduction_disabled_reproduces_the_frozen_pre_milestone_9_episode() -> None:
    """A whole default episode is bit-identical to the build before this milestone.

    This is the gate's "every new constant defaults so the pre-Milestone-9 arena is
    reproduced exactly -- and assert that", and it is asserted at the strongest
    granularity available: not a summary statistic, not a mean over episodes, but every
    float of every array on every step.

    Three things had to be arranged for it to be true, and each of them would have
    broken it silently:

    * **Sexes are drawn after the layout.** Every spawn consumes ``env._rng``, so
      drawing sexes first would shift the obstacles, the agents and the food for every
      seed in the project. With reproduction off no draw is taken at all.
    * **Dormant rows are not sampled a spawn position.** Otherwise a wider roster would
      shift the food nodes sampled after it, and a reproduction arm would run different
      held-out layouts from every arm before it.
    * **The pregnancy multiplier is exactly 1.0**, so the two multiplications it was
      threaded into are bit-for-bit no-ops rather than nearly so.
    """
    assert _default_episode_fingerprint() == PRE_M9_EPISODE


# Every config that describes the arena earlier milestones were measured in. The
# Milestone 9 arms are deliberately not here: they are the ones that carry the block.
REFERENCE_CONFIGS = (
    "default.yaml",
    "exp1_predators_vs_frozen_prey.yaml",
    "exp2_prey_vs_frozen_predators.yaml",
    "exp3_degenerate_control.yaml",
)


def test_no_reference_config_carries_a_reproduction_block() -> None:
    """The reference configs describe the retired arena, so their runs stay comparable.

    The same guard the traits and carcass blocks have. A reproduction block landing in
    ``configs/default.yaml`` would silently change the arena every figure in this
    project
    was measured in, and ``git diff configs/default.yaml`` staying empty is a reviewer's
    check rather than a test's -- this is the test's half of it.

    The list is explicit rather than a glob, and that is the point: a glob would have to
    be loosened the moment a Milestone 9 arm config appeared, which is exactly when a
    guard like this stops guarding. Every file named here is checked, and any file added
    to ``configs/`` that is meant to be a reference arena has to be added here too.
    """
    for name in REFERENCE_CONFIGS:
        path = Path("configs") / name
        assert path.is_file(), path
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        assert "reproduction" not in raw, path
        assert "identity" not in raw, path


def test_the_two_stage_configs_differ_in_exactly_one_field() -> None:
    """Stage A and Stage B are one variable apart, in the file rather than in a claim.

    Stage A is the control for Stage B, so the comparison is worth nothing unless the
    two arenas are identical in every other respect -- and this project has published a
    comparison whose arms differed in a second way before. Checked line by line over the
    non-comment lines of both files, so a metabolic rate or a slot count edited into one
    of them fails here rather than in a report nobody re-derives.

    Two lines may differ: ``offspring_credit``, which is the treatment, and
    ``experiment``, which only names the run directory.
    """

    def code(path: Path) -> list[str]:
        return [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    stage_a = code(Path("configs/m9_stage_a.yaml"))
    stage_b = code(Path("configs/m9_stage_b.yaml"))
    assert len(stage_a) == len(stage_b)
    differing = [(x, y) for x, y in zip(stage_a, stage_b) if x != y]
    assert differing == [
        ("  offspring_credit: false", "  offspring_credit: true"),
        ("  experiment: m9_stage_a", "  experiment: m9_stage_b"),
    ], differing

    # And both really do describe the arm this milestone measures.
    from src.algorithms.mappo import TrainerConfig

    for path, credit in (
        ("configs/m9_stage_a.yaml", False),
        ("configs/m9_stage_b.yaml", True),
    ):
        config = TrainerConfig.load(path)
        assert config.reproduction.enabled
        assert config.reproduction.offspring_credit is credit
        assert config.identity.visible is False
        assert config.reproduction.extra_predator_slots == 4
        assert config.reproduction.extra_prey_slots == 8
        # Nothing outside the two new blocks moved: the arena, the metabolism and the
        # PPO settings are the shipped default's, which is what "change nothing the
        # stages do not name" means as a test.
        reference = TrainerConfig.load("configs/default.yaml")
        assert config.env == reference.env
        assert config.metabolism == reference.metabolism
        assert config.ppo == reference.ppo
        assert config.traits == reference.traits
        assert config.carcass == reference.carcass


# --- The observation: both directions, each with its own failure mode --------


def test_a_neighbour_sex_is_observable_or_a_mate_cannot_be_told_from_a_rival() -> None:
    """The density block reports each ranked neighbour's sex, on both team halves.

    This is the check Milestone 3b did not have. Its damage mechanic was invisible --
    a Prey at 1 health three metres in front of a Predator changed zero bits of that
    Predator's observation -- so "packs did not emerge" was a statement about
    unobservable information. Sex is the same shape of risk one milestone later: without
    this field every teammate is the same candidate and mating is not learnable at all.

    Asserted by **relabelling** rather than by reading the block: flipping one
    neighbour's sex must move exactly the floats that describe that neighbour and
    nothing else. Reading the block would pass on a builder that wrote a constant.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    observer = int(world.team_rows(PREY)[0])
    observer_id = world.agent_ids[observer]
    before = build_observation(observer_id, world)

    # A different prey, so the observer's own sex is untouched and only a neighbour slot
    # can move.
    neighbour = int(world.team_rows(PREY)[1])
    assert neighbour != observer
    world.sex[neighbour] = -world.sex[neighbour]
    after = build_observation(observer_id, world)

    moved = np.flatnonzero(before != after)
    assert moved.size, "flipping a neighbour's sex moved nothing in the observation"
    density = range(
        obs.SELF_STATE_DIM + obs.RAYCAST_DIM,
        obs.SELF_STATE_DIM + obs.RAYCAST_DIM + obs.DENSITY_DIM,
    )
    assert set(moved.tolist()) <= set(density), moved.tolist()
    # And only the sex field of a slot, never a distance, bearing, health or motion one.
    for column in moved:
        offset = int(column) - (obs.SELF_STATE_DIM + obs.RAYCAST_DIM)
        assert offset % obs.NEIGHBOR_FIELDS == 5, offset
    # Both halves of the block carry it: an enemy's sex matters too, because a pregnant
    # female is slower prey and a Predator that cannot see which Prey are female cannot
    # select for the mechanic this milestone's central claim is about.
    predator_id = world.agent_ids[int(world.team_rows(PREDATOR)[0])]
    enemy_half = build_observation(predator_id, world)[
        obs.SELF_STATE_DIM
        + obs.RAYCAST_DIM
        + obs.NEIGHBOR_FIELDS * obs.NEIGHBORS_PER_TEAM :
    ][: obs.NEIGHBOR_FIELDS * obs.NEIGHBORS_PER_TEAM]
    assert np.any(enemy_half[5 :: obs.NEIGHBOR_FIELDS] != SEX_NONE)


def test_own_sex_and_own_pregnancy_are_observable_to_their_owner() -> None:
    """A carrying female can perceive that she is carrying, and how far along.

    Without this a female whose thrust and top speed are scaled by
    ``pregnant_speed_scale`` has no channel that says why she is slower, so she cannot
    learn to behave differently while carrying -- the mechanic would be a cost with no
    corresponding state, which is the 3b defect pointed at the other half of the design.

    Two channels rather than one, and the reason is the reading at the boundary:
    ``(1.0, 0.0)`` is "conceived this step" and ``(0.0, 0.0)`` is "not pregnant". A
    progress channel alone would make those the same float, which is exactly the defect
    :data:`~src.envs.observation.ABSENT_NEIGHBOR_HEALTH` exists to avoid.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    female, _ = _pair_up(environment, PREY)
    female_id = world.agent_ids[female]

    block = build_observation(female_id, world)[obs.REPRO_START :]
    assert block.size == obs.REPRO_DIM
    np.testing.assert_allclose(block, [SEX_FEMALE, 0.0, 0.0])

    world.pregnant[female] = True
    world.gestation[female] = 0
    conceived = build_observation(female_id, world)[obs.REPRO_START :]
    np.testing.assert_allclose(conceived, [SEX_FEMALE, 1.0, 0.0])
    assert not np.array_equal(conceived, block), (
        "conceiving changed nothing in the observation, so a pregnant female cannot "
        "perceive her own condition and the flag channel is doing no work"
    )

    world.gestation[female] = ARM.gestation_steps // 2
    halfway = build_observation(female_id, world)[obs.REPRO_START :]
    assert halfway[2] == pytest.approx(0.5)

    # Gestation complete but blocked by a full roster: progress pins at 1.0 rather than
    # running past it, which is what "carrying, ready, and blocked" reads as from
    # inside.
    world.gestation[female] = 4 * ARM.gestation_steps
    np.testing.assert_allclose(
        build_observation(female_id, world)[obs.REPRO_START :],
        [SEX_FEMALE, 1.0, 1.0],
    )
    # Read off ``repro_vector`` as well, which is BEFORE the vector-wide clip. The clip
    # would hide a missing bound entirely: at four times the gestation length the raw
    # channel is 4.0, the clip flattens it to 1.0, and the assertion above passes on a
    # builder with no bound in it at all. The batched path is checked the same way,
    # since it computes the bound separately.
    assert obs.repro_vector(world.agents[female_id])[2] == pytest.approx(1.0)
    assert build_observations(world, [female_id])[female_id][
        obs.REPRO_START + 2
    ] == pytest.approx(1.0)
    # A male reads its own sex and two zeros, and a Predator in an arena with sexes
    # reads a sex too -- reproduction is on both sides.
    male_id = world.agent_ids[int(world.team_rows(PREY)[1])]
    assert build_observation(male_id, world)[obs.REPRO_START] in (SEX_FEMALE, SEX_MALE)
    predator_id = world.agent_ids[int(world.team_rows(PREDATOR)[0])]
    assert build_observation(predator_id, world)[obs.REPRO_START] != SEX_NONE


def test_the_two_observation_paths_agree_on_the_reproduction_channels() -> None:
    """The batched pass and the reference builder agree exactly at the new width.

    The parity test this milestone owes, and it is run with a live population that is
    mid-gestation and mid-attrition rather than at reset: the batched density pass
    writes the sex field through a masked ``np.where`` over ranked slots, and the
    reference builder writes it through a strided slice, so a disagreement can only
    appear where a slot is empty or a neighbour has just died.

    Compared from the density block to the end of the vector, at a tolerance of
    **exactly zero**. That is the range Milestone 9 touched, and every channel in it is
    a copy or a division by a configured integer rather than the accumulating geometry
    the raycast block is, so anything but a zero difference is a layout error. The
    raycast block is left to
    ``test_batched_observations_match_the_reference_implementation``, which owns the
    float32 tangency tolerance it needs and would only be weakened by being restated
    here -- and which cannot exercise the sex field at all, because it builds an arena
    with no sexes in it and every reading there is 0.0 on both paths.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    female, male = _pair_up(environment, PREY)
    _run(environment, 25)

    world.pregnant[female] = True
    world.gestation[female] = 7
    # Kill a Prey and a Predator, so ranked slots on both halves fall back to the pad.
    world.alive[int(world.team_rows(PREY)[-1])] = False
    world.alive[int(world.team_rows(PREDATOR)[-1])] = False
    live = [world.agent_ids[row] for row in np.flatnonzero(world.alive)]

    tail = slice(obs.SELF_STATE_DIM + obs.RAYCAST_DIM, obs.OBS_DIM)
    batched = build_observations(world, live)
    for agent_id in live:
        reference = build_observation(agent_id, world)
        assert batched[agent_id].shape == (OBS_DIM,)
        np.testing.assert_array_equal(
            batched[agent_id][tail], reference[tail], agent_id
        )
    # And the block really was exercised: somebody is pregnant and somebody's ranked
    # slots are padded, or this test would pass on two builders that both wrote zeros.
    assert bool(world.pregnant.any())
    padded = [
        build_observation(agent_id, world)[tail][5 :: obs.NEIGHBOR_FIELDS]
        for agent_id in live
    ]
    assert any(SEX_NONE in row for row in np.asarray(padded)[:, : obs.DENSITY_DIM])


def test_no_reproduction_channel_saturates_in_a_real_rollout() -> None:
    """The three new floats and the sex field stay inside the clip, and vary.

    Two failures, not one. **Saturation** is a channel pinned at the clip, which throws
    away every distinction above it -- the defect that normalized velocity by the
    cruise cap while sprinting agents ran past it. A **constant** channel is worse and
    passes any bound: a sex field nothing ever wrote to would read 0.0 forever and
    every assertion about the range would hold.

    Sex is deliberately allowed to reach the ends of the range: it is a two-valued sign,
    so |1.0| is the reading and not saturation. What is checked for it is that both
    values appear and that the absent pad appears too, which is three distinguishable
    states in a channel that has exactly three.

    **The range is read BEFORE the clip, because after it there is nothing to read.**
    This loop used to assert ``(np.abs(vector) <= 1.0).all()`` on the observation
    ``build_observation`` returns, and that line could not fail: the function ends in
    ``np.clip(observation, -1.0, 1.0)``, so the bound is a property of the clip and says
    nothing about any channel -- a gestation running past 1.0 was hidden by exactly the
    operation the assertion was reading. ``repro_vector`` is the pre-clip source for the
    three reproduction floats, so the bound is read there instead, and while this
    arena's roster has room the gestation channel is additionally required not to sit
    *at* the bound, because it is a continuum and a reading pinned at 1.0 has thrown
    away every distinction above it.

    The pin itself is exercised at the end, on a roster with **no** dormant rows. There
    a completed gestation has nowhere to land, so the female stays pregnant and the
    channel is supposed to read exactly 1.0 -- which is the one state in which the
    ``min`` in ``repro_vector`` is load-bearing, and therefore the only state in which
    its removal is detectable at all.
    """
    environment = _env()
    environment.reset(seed=SEED)
    _pair_up(environment, PREY)
    _pair_up(environment, PREDATOR)

    seen: dict[str, set] = {"sex": set(), "flag": set()}
    progress: list[float] = []
    density_start = obs.SELF_STATE_DIM + obs.RAYCAST_DIM
    for _ in range(120):
        if not environment.agents:
            break
        environment.world.energy[environment.world.alive] = MAX_ENERGY
        observations, *_ = environment.step(_rest(environment))
        for agent_id, vector in observations.items():
            assert np.isfinite(vector).all()
            raw = obs.repro_vector(environment.world.agents[agent_id])
            assert np.isfinite(raw).all()
            assert float(np.abs(raw).max()) <= 1.0, raw
            # Not merely inside the bound: strictly inside it. A gestation that reads
            # 1.0 is a female the channel can no longer distinguish from one carrying
            # for twice as long.
            assert float(raw[2]) < 1.0, raw
            np.testing.assert_allclose(vector[obs.REPRO_START : obs.OBS_DIM], raw)
            block = vector[density_start : density_start + obs.DENSITY_DIM]
            seen["sex"] |= set(np.round(block[5 :: obs.NEIGHBOR_FIELDS], 6).tolist())
            seen["flag"].add(float(vector[obs.REPRO_START + 1]))
            progress.append(float(vector[obs.REPRO_START + 2]))

    # Literals, not the constants. Reading the constants back would make the assertion
    # self-fulfilling: move SEX_NONE onto SEX_MALE and a comparison written in terms of
    # SEX_NONE still passes while every absent neighbour is now advertised as a male
    # one, which is precisely the ABSENT_NEIGHBOR_HEALTH defect this scale was designed
    # around.
    # Exactly the three legal values and nothing between them, tightened from a superset
    # check: the sex slot holding a health reading would satisfy a superset.
    assert seen["sex"] == {1.0, -1.0, 0.0}, sorted(seen["sex"])
    assert len({SEX_FEMALE, SEX_MALE, SEX_NONE}) == 3
    assert SEX_NONE not in (SEX_FEMALE, SEX_MALE)
    assert seen["flag"] == {0.0, 1.0}, sorted(seen["flag"])
    # Gestation progress is a genuine continuum and must not be pinned at either end.
    values = np.unique(np.round(progress, 6))
    assert values.size > 3, values
    assert 0.0 < float(values.max()) < 1.0, float(values.max())

    # The pin, on the only roster where it binds: no dormant rows, so the birth fails,
    # the mother stays pregnant and her gestation counter runs past ``gestation_steps``.
    # Read pre-clip, so removing the ``min`` is visible here rather than absorbed by
    # ``np.clip`` on the way out of ``build_observation``.
    capped = _env(reproduction=_arm(extra_predator_slots=0, extra_prey_slots=0))
    capped.reset(seed=SEED)
    mother, _ = _pair_up(capped, PREY)
    _run(capped, ARM.gestation_steps + 12)
    assert capped.reproduction_counters.failed_births > 0
    assert bool(capped.world.pregnant[mother])
    assert int(capped.world.gestation[mother]) > ARM.gestation_steps
    pinned = obs.repro_vector(capped.world.agents[capped.world.agent_ids[mother]])
    assert float(pinned[2]) == 1.0, pinned
    assert float(np.abs(pinned).max()) <= 1.0, pinned


def test_both_paths_break_an_exact_distance_tie_the_same_way() -> None:
    """A newborn stands on its mother, so exact neighbour ties are now reachable.

    Through Milestone 8 this could not be reached: two agents at exactly equal range is
    measure-zero in a continuous arena, and the two observation builders were free to
    break the tie in whatever order their own ``argsort`` happened to produce -- over
    the
    team's members in the reference builder and over every living agent in the batched
    one. ``_activate_slot`` puts a newborn at **exactly** its mother's position, so the
    tie is now a normal occurrence at every single birth, and under the default
    quicksort the two paths reported the two of them in opposite slots and therefore
    disagreed about which sex was nearer.

    This is the same class of defect as the raycast parity divergence and as the M6
    parity test's categorical beams -- two implementations of one quantity -- and it was
    found by the parity test rather than in a report, which is what that test is for.

    **The tie is a real birth, not a hand-moved male.** It used to be built by setting
    one male's position onto a female's, which verified the stable sort while leaving
    the condition the stable sort exists for -- ``_activate_slot`` placing a newborn at
    exactly its mother's position -- unverified by anything at all. Layout seed 1 rather
    than ``SEED`` because the assertion below needs the newborn to be the *opposite* sex
    to its mother, and a birth draws that from ``female_ratio``: on 4242 the child is
    another female and the sex channel the wrong order would swap holds the same value
    in both slots, which would make this test pass against the defect.
    """
    environment = _env()
    environment.reset(seed=1)
    world = environment.world
    # A coincident pair among otherwise scattered teammates, which is what a birth
    # produces and what the mutation is detectable against. A tie inside an array whose
    # other elements are all equal comes out ascending under either sort at these sizes;
    # a tie inside a *varied* array is where an unstable partition reorders the pair,
    # and the two builders sort different index spaces -- this one over the team, the
    # batched one over every living agent -- so they land on opposite orders.
    female, _ = _pair_up(environment, PREY)
    for _ in range(ARM.gestation_steps + 3):
        world.energy[world.alive] = MAX_ENERGY
        environment.step(_rest(environment))
        if environment.reproduction_counters.births:
            break
    assert environment.reproduction_counters.births >= 1
    born = np.flatnonzero(world.alive & ~world.spawned)
    assert born.size >= 1
    child = int(born[0])

    tail = slice(obs.SELF_STATE_DIM + obs.RAYCAST_DIM, obs.OBS_DIM)
    live = [world.agent_ids[row] for row in np.flatnonzero(world.alive)]
    batched = build_observations(world, live)
    for agent_id in live:
        np.testing.assert_array_equal(
            batched[agent_id][tail], build_observation(agent_id, world)[tail], agent_id
        )
    # The tie really was exact and the arena really produced it, or this test proves
    # nothing about ties: the newborn stands on its mother because the birth put it
    # there, and the pair differ in the one channel a wrong order would swap.
    assert not (world.positions[child] - world.positions[female]).any()
    assert world.sex[child] != world.sex[female]
    assert float(world.sex[female]) == SEX_FEMALE
    assert float(world.sex[child]) == SEX_MALE


# --- A dormant slot, a dead slot, and a newborn -------------------------------


def test_a_dormant_slot_is_indistinguishable_from_a_dead_one() -> None:
    """Nothing in the arena can tell an unborn roster row from a corpse.

    This is the property the whole milestone's tractability rests on. Reproduction is a
    dormant slot being activated inside a fixed maximum roster, not an array growing,
    and
    that only works if ``alive`` clear is a complete description of "not here" -- so a
    dormant row must be absent from the occluder set, unrankable as a neighbour,
    unstrikeable, and written into the critic's state exactly as a dead row is. If any
    path needed a third liveness value, the buffers and the critic would have needed to
    know about reproduction too.
    """
    environment = _env()
    observations, _ = environment.reset(seed=SEED)
    world = environment.world
    dormant = np.flatnonzero(world.dormant)
    assert dormant.size == 12, dormant
    assert not world.alive[dormant].any()
    assert not world.spawned[dormant].any()

    # Not in the roster the environment asks for actions from, and not observed.
    assert set(observations) == set(environment.agents)
    for row in dormant:
        assert world.agent_ids[row] not in environment.agents
        assert world.agent_ids[row] not in observations

    # Not an occluder, so no beam can resolve one.
    occluders = collect_occluders(world)
    for row in dormant:
        assert occluders.agent_columns[row] == -1
        assert world.agent_ids[row] not in occluders.agent_rows

    # Not rankable as a neighbour: the density block of a living agent must never carry
    # a dormant row's sex, and the way to check that is to make a dormant row's sex the
    # one thing that would show if it leaked.
    world.sex[dormant] = SEX_FEMALE
    world.positions[dormant] = world.positions[int(world.team_rows(PREY)[0])]
    before = {a: build_observation(a, world) for a in environment.agents}
    world.sex[dormant] = SEX_MALE
    for agent_id, vector in before.items():
        np.testing.assert_array_equal(
            vector, build_observation(agent_id, world), agent_id
        )

    # And the critic reads a dormant row exactly as it reads a dead one. The sexes the
    # leak check above wrote into the dormant rows are undone first: a dormant row
    # really has none, and leaving one there would make the dead row's retained sex
    # agree with it by accident -- which is the same reading for the wrong reason.
    world.sex[dormant] = SEX_NONE
    state = environment.state()
    width = obs.GLOBAL_STATE_PER_AGENT
    killed = int(world.team_rows(PREY)[0])
    world.alive[killed] = False
    world.positions[killed] = 0.0
    world.velocities[killed] = 0.0
    world.health[killed] = 0.0
    world.sex[killed] = SEX_MALE
    world.gestation[killed] = 0
    dead_block = environment.state()[killed * width : (killed + 1) * width]
    for row in dormant:
        block = state[row * width : (row + 1) * width]
        assert block[4] == 0.0
        np.testing.assert_array_equal(block[0:4], np.zeros(4, dtype=np.float32))
        if bool(world.is_predator[row]) == bool(world.is_predator[killed]):
            np.testing.assert_array_equal(block, dead_block, row)


def test_a_newborn_is_indistinguishable_from_a_spawned_agent() -> None:
    """Every field of a newborn's row is what a spawned agent's row holds at reset.

    The gate asks for this by name, and the reason it is a test rather than a reading of
    ``_activate_slot`` is that the guarantee has to survive a future edit somewhere
    else: a field added to ``WorldState`` and not written at a birth would leave a
    newborn carrying whatever a dormant row happened to hold, and every existing
    assertion would
    still pass. So the comparison is **derived from the world's own arrays** rather than
    from a list of names transcribed here.

    Both axes of ``damage_dealt`` are included. A dormant row cannot strike and cannot
    be struck, so they are already zero -- and that is exactly why they are checked
    here: the invariant has to be local to the birth rather than an inference about the
    rest of the arena, because a recycled slot is the one thing that would break it.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    reference = int(world.team_rows(PREY)[0])
    female, _ = _pair_up(environment, PREY)

    # Stepped one at a time and inspected on the birth step itself. ``_run`` tops the
    # population's energy up so nothing starves before it can mate, and that would
    # refill the newborn too -- so the one field the birth is supposed to set would be
    # checked against a value the harness wrote.
    for _ in range(ARM.gestation_steps + 3):
        world.energy[world.alive] = MAX_ENERGY
        environment.step(_rest(environment))
        if environment.reproduction_counters.births:
            break
    assert environment.reproduction_counters.births >= 1
    born = np.flatnonzero(world.alive & ~world.spawned)
    assert born.size >= 1
    child = int(born[0])
    assert not world.dormant[child]

    # **Born AT the mother, facing the way she faces.** The placement is part of the
    # design and nothing asserted it: moving the newborn to (0, 0) left 376 tests
    # passing.
    # It is also the stated premise of ``test_both_paths_break_an_exact_distance_tie``,
    # which used to build its tie by hand -- so the stable sort was verified while the
    # condition the stable sort exists for was not. Read on the birth step itself,
    # because the next ``step`` moves them apart.
    np.testing.assert_array_equal(world.positions[child], world.positions[female])
    assert float(world.orientations[child]) == float(world.orientations[female])
    # And she is not standing at the origin, so an all-zero placement would differ.
    assert world.positions[female].any()

    # A newborn's own row, against what a spawned agent's row holds at reset.
    fresh = _env()
    fresh.reset(seed=SEED)
    origin = fresh.world
    assert float(world.health[child]) == pytest.approx(ARM.newborn_health)
    assert float(world.energy[child]) == pytest.approx(ARM.newborn_energy)
    assert float(world.stamina[child]) == MAX_STAMINA
    assert float(origin.stamina[reference]) == MAX_STAMINA
    assert int(world.cooldown[child]) == int(origin.cooldown[reference]) == 0
    assert int(world.steps_since_struck[child]) == NEVER_STRUCK
    assert int(world.mating_cooldown[child]) == 0
    assert not bool(world.pregnant[child])
    assert int(world.gestation[child]) == 0
    assert int(world.sire[child]) == -1
    assert float(world.sex[child]) in (SEX_FEMALE, SEX_MALE)
    assert not world.velocities[child].any()
    assert not world.damage_dealt[child, :].any()
    assert not world.damage_dealt[:, child].any()

    # And it is a full participant: acted for, observed, strikeable, starvable.
    child_id = world.agent_ids[child]
    assert child_id in environment.agents
    observations, *_ = environment.step(_rest(environment))
    assert child_id in observations
    assert observations[child_id].shape == (OBS_DIM,)
    occluders = collect_occluders(world)
    assert occluders.agent_columns[child] >= 0
    assert child_id in occluders.agent_rows
    assert child in world.team_rows(PREY).tolist()
    # Nothing in the sensory or reward path branches on how a row came to be alive: the
    # only array that records it is ``spawned``, and this is the statement that it is
    # the only one. Derived from the world's attributes rather than listed, so an array
    # added later is covered.
    branching = {
        name
        for name, value in vars(world).items()
        if isinstance(value, np.ndarray)
        and value.dtype == bool
        and value.shape == world.alive.shape
    }
    assert branching == {"alive", "is_predator", "pregnant", "spawned", "dormant"}


def test_a_birth_into_a_full_roster_fails_cleanly() -> None:
    """The roster does not grow, the mother stays pregnant, and nothing is corrupted.

    A population pressing its own cap is a finding rather than an error, so the failure
    has to be counted and survivable: the gestation stays complete, the speed penalty
    goes on being paid, and the birth is retried on every subsequent step. What must not
    happen is an exception, a thirteenth Prey, or a mother silently emptied of her
    pregnancy as though she had delivered.
    """
    environment = _env(reproduction=_arm(extra_prey_slots=0, extra_predator_slots=0))
    environment.reset(seed=SEED)
    world = environment.world
    roster = len(environment.possible_agents)
    assert roster == 12
    assert not world.dormant.any(), "this arena is supposed to have no room in it"
    female, male = _pair_up(environment, PREY)

    _run(environment, ARM.gestation_steps + 6)
    counters = environment.reproduction_counters
    assert counters.matings >= 1
    assert counters.failed_births >= 1, counters
    assert counters.births == 0, counters
    # The roster never grew, and the mother is still carrying.
    assert len(environment.possible_agents) == roster
    assert len(world.agent_ids) == roster
    assert world.alive.size == roster
    assert world.damage_dealt.shape == (roster, roster)
    assert bool(world.pregnant[female])
    assert int(world.gestation[female]) >= ARM.gestation_steps
    assert int(world.sire[female]) == male
    # She is still paying for it, which is what makes a blocked birth a real cost.
    assert environment._pregnancy_authority()[female] == pytest.approx(
        ARM.pregnant_speed_scale
    )
    # And the failure is retried rather than latched: every step past completion adds
    # one.
    before = counters.failed_births
    _run(environment, 3)
    assert counters.failed_births > before


def test_a_slot_is_never_recycled_within_an_episode() -> None:
    """A dead newborn's row is not reused, so one buffer slot holds at most one agent.

    This is a rollout-buffer property enforced in the arena, which is the only place it
    can be enforced. ``TeamRolloutBuffer`` is rectangular and indexed by slot; a slot
    holding two agents in one episode would put the second one's transitions in the
    first
    one's row, and the backward GAE recursion -- which closes a chain on
    ``agent_dones`` -- would run the second agent's returns back through the first
    agent's steps. It would also hand the newborn the dead agent's standing row and
    column of ``damage_dealt``, so a Predator could be paid a capture reward for a kill
    it made on a different animal.

    ``dormant`` is what makes it structural rather than incidental: it is cleared at a
    birth and never set again, so the set a birth may draw from only ever shrinks.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    female, _ = _pair_up(environment, PREY)
    for _ in range(ARM.gestation_steps + 2):
        world.energy[world.alive] = MAX_ENERGY
        environment.step(_rest(environment))
        if environment.reproduction_counters.births:
            break
    child = int(np.flatnonzero(world.alive & ~world.spawned)[0])

    # Kill the newborn and let the mother conceive and deliver again.
    world.alive[child] = False
    world.health[child] = 0.0
    dormant_after_death = world.dormant.copy()
    assert not dormant_after_death[child], "a dead row must not become dormant again"

    world.mating_cooldown[:] = 0
    _pair_up(environment, PREY)
    for _ in range(2 * ARM.gestation_steps + 6):
        world.energy[world.alive] = MAX_ENERGY
        environment.step(_rest(environment))
        if environment.reproduction_counters.births >= 2:
            break
    assert environment.reproduction_counters.births >= 2
    # The second newborn took a different row, and the dead one stayed dead.
    assert not bool(world.alive[child])
    born = np.flatnonzero(world.alive & ~world.spawned)
    assert child not in born.tolist()
    # And the dormant set only ever shrank.
    assert (world.dormant <= dormant_after_death).all()


# --- Mating, gestation and the price of both -----------------------------------


def test_gestation_lasts_exactly_the_configured_number_of_steps() -> None:
    """Conceive on step t, deliver on step ``t + gestation_steps``, never t+/-1.

    An off-by-one here is the difference between a pregnancy that costs
    ``gestation_steps`` of reduced speed and one that costs a step more or less, and
    nothing else in the arena would show it. The clock is advanced in
    ``_advance_timers``, which runs **before** birth resolution, so both halves of the
    ordering are pinned by this: advancing after would deliver a step late, and reading
    ``>`` instead of ``>=`` would never deliver at all.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    female, male = _pair_up(environment, PREY)

    world.energy[world.alive] = MAX_ENERGY
    environment.step(_rest(environment))
    assert environment.reproduction_counters.matings == 1
    assert bool(world.pregnant[female])
    conceived = int(world.step)
    assert int(world.gestation[female]) == 0

    for elapsed in range(1, ARM.gestation_steps + 1):
        world.energy[world.alive] = MAX_ENERGY
        environment.step(_rest(environment))
        delivered = environment.reproduction_counters.births == 1
        assert delivered == (elapsed == ARM.gestation_steps), (elapsed, delivered)
    assert int(world.step) - conceived == ARM.gestation_steps
    assert not bool(world.pregnant[female])
    assert int(world.gestation[female]) == 0
    assert int(world.sire[female]) == -1
    # Delivering spends her mating cooldown, so she cannot conceive again on the same
    # step she gave birth -- which is what makes resolving births before matings safe.
    assert int(world.mating_cooldown[female]) == ARM.mating_cooldown


def test_a_birth_moves_energy_and_never_creates_it() -> None:
    """The newborn's energy is exactly what the two parents paid, to the last float.

    Energy has exactly two sources in this arena, a kill and a graze, and every guard in
    ``MetabolismConfig`` and ``CarcassConfig`` exists to stop a third one appearing. A
    birth is the obvious place for one to appear by accident, so the default is an
    equality -- ``newborn_energy`` 50.0 against two contributions of 25.0 -- and
    ``ReproductionConfig.__post_init__`` refuses any setting that would break it.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    female, male = _pair_up(environment, PREY)
    before = world.energy[[female, male]].copy()

    environment.step(_rest(environment))
    assert environment.reproduction_counters.matings == 1
    paid = before - world.energy[[female, male]]
    # Each parent paid the cost plus one step of metabolism, which is the same for both.
    assert paid[0] == pytest.approx(paid[1], abs=1e-4)
    assert float(paid.min()) > ARM.mating_energy_cost
    assert ARM.newborn_energy == pytest.approx(2.0 * ARM.mating_energy_cost)
    # And the guard is live: a newborn worth more than the parents paid is refused.
    with pytest.raises(ValueError, match="CREATES energy"):
        _arm(newborn_energy=2.0 * ARM.mating_energy_cost + 0.1)


def test_every_mating_attempt_is_classified_exactly_once() -> None:
    """The refusal breakdown sums to the attempt count, on a long real rollout.

    This is the property that makes the breakdown *evidence* rather than decoration, and
    telling a null result from a bug is why it exists: "births at zero because the
    reward does not move behaviour" is a result and "births at zero because the mating
    predicate can never be true" is a bug, and the only thing that separates them is a
    refusal count that accounts for every chance the arena had. A breakdown that
    double-counted an already-pregnant female on a fresh cooldown would over-report both
    causes and sum to more than the attempts, and every individual number would still
    look plausible.

    ``ready_without_partner`` is deliberately **not** in the sum: it is counted over a
    different denominator -- a female who satisfies every predicate she controls and has
    nobody in range is not an attempt at all -- which is why the "no partner in range"
    cause is reported separately.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    _pair_up(environment, PREY)
    _pair_up(environment, PREDATOR)
    rng = np.random.default_rng(11)
    counters = environment.reproduction_counters
    for _ in range(150):
        if not environment.agents:
            break
        # Energy topped up on a coin flip rather than always, so the energy refusal and
        # the cooldown refusal both get a chance to be the binding one.
        if rng.random() < 0.5:
            world.energy[world.alive] = MAX_ENERGY
        environment.step(
            {
                agent_id: rng.uniform(-1.0, 1.0, 4).astype(np.float32)
                for agent_id in environment.agents
            }
        )
        assert counters.attempts == (
            counters.matings
            + counters.refused_pregnant
            + counters.refused_energy
            + counters.refused_cooldown
            + counters.refused_taken
        ), counters

    # And the rollout actually exercised more than one branch, or the sum is trivial.
    assert counters.attempts > 0
    assert counters.matings > 0
    exercised = [
        counters.refused_pregnant,
        counters.refused_energy,
        counters.refused_cooldown,
    ]
    assert sum(1 for count in exercised if count) >= 2, counters
    assert counters.ready_without_partner > 0


def test_the_pregnancy_penalty_scales_thrust_and_not_only_the_ceiling() -> None:
    """A pregnant female is measurably slower **at the speed she actually runs at**.

    This is the mechanic the whole milestone is built around, and the reason it is
    tested on a measured terminal speed rather than on the multiplier is Milestone 5.
    The speed
    *ceiling* is not this arena's speed control: thrust against drag converges at
    ``DRAG_LIMITED_SPEED`` = 16.0 m/s, above the 12.0 cruise ceiling, and only 0.28% of
    live Prey agent-steps reach that ceiling at all. A pregnancy that scaled the ceiling
    alone would therefore be very nearly inert -- which is precisely how the sprint
    trait came to buy less than the 1.6x it advertises -- so the scale is applied to
    thrust as well, and what that has to move is the drag-limited speed.

    Measured by flooring the throttle from rest and reading the speed reached, which is
    the same quantity ``scripts/m5_hare_report.py`` measures per arm, and measured
    **while
    sprinting**, which is the one regime that separates the two hypotheses:

    * cruising, the 12.0 ceiling binds at 16.0's expense, so a pregnant female reads
      ``0.7 x 12.0`` = 8.4 whether the scale touched thrust or only the ceiling. That
      reading cannot tell them apart.
    * sprinting, the 19.2 ceiling is unreachable and drag binds at 16.0. Scaling only
    the
      ceiling would give ``0.7 x 19.2`` = 13.44, because the ceiling would start
      binding; scaling thrust gives ``0.7 x 16.0`` = 11.2. Those differ by 2.24 m/s, and
      the measurement below has to land on the second one.
    """

    def terminal_speed(pregnant: bool, sprint: float) -> float:
        environment = _env()
        environment.reset(seed=SEED)
        world = environment.world
        row = int(world.team_rows(PREY)[0])
        world.pregnant[row] = pregnant
        # Full stamina and health held, so neither ramp contaminates the reading, and no
        # obstacle in front of it.
        for _ in range(90):
            world.stamina[:] = MAX_STAMINA
            world.health[:] = MAX_HEALTH
            world.energy[:] = MAX_ENERGY
            world.positions[row] = (40.0, 40.0)
            for _ in range(FRAME_SKIP):
                environment._integrate(
                    np.tile(
                        np.array([1.0, 0.0, sprint, 0.0], dtype=np.float32),
                        (len(world.agent_ids), 1),
                    ),
                    world.alive.copy(),
                )
        return float(np.hypot(*world.velocities[row]))

    burst = float(TRIGGER_THRESHOLD) + 0.25
    plain = terminal_speed(False, burst)
    carrying = terminal_speed(True, burst)
    # Sprinting, drag binds and the 19.2 ceiling does not -- Milestone 5's finding,
    # re-measured here rather than quoted.
    assert plain == pytest.approx(DRAG_LIMITED_SPEED, rel=1e-3), plain
    assert plain < obs.MAX_SPEED * obs.SPRINT_MULTIPLIER
    # And the pregnant reading lands on the thrust-scaled drag limit, not on the
    # ceiling-scaled one. These are 11.2 and 13.44, so the assertion has 2.24 m/s of
    # room and is not a restatement of the multiplier.
    thrust_scaled = ARM.pregnant_speed_scale * DRAG_LIMITED_SPEED
    ceiling_scaled = ARM.pregnant_speed_scale * obs.MAX_SPEED * obs.SPRINT_MULTIPLIER
    assert carrying == pytest.approx(thrust_scaled, rel=1e-3), carrying
    assert carrying < ceiling_scaled - 1.0, (carrying, ceiling_scaled)
    assert carrying < plain

    # Cruising, the cost is the ceiling's -- reported because it is the regime the arena
    # spends nearly all its time in, and it is a real 3.6 m/s.
    cruise_plain = terminal_speed(False, 0.0)
    cruise_carrying = terminal_speed(True, 0.0)
    assert cruise_plain == pytest.approx(obs.MAX_SPEED, rel=1e-3), cruise_plain
    assert cruise_carrying == pytest.approx(
        ARM.pregnant_speed_scale * obs.MAX_SPEED, rel=1e-3
    ), cruise_carrying


# --- What is paid, and what is only counted ------------------------------------


def _deliver(environment: ApexMatrixEnv, team: str = PREY) -> tuple[int, int, dict]:
    """Mate one pair of ``team``, run to the birth, and return the last infos dict."""
    world = environment.world
    female, male = _pair_up(environment, team)
    infos: dict = {}
    for _ in range(ARM.gestation_steps + 3):
        world.energy[world.alive] = MAX_ENERGY
        *_, infos = environment.step(_rest(environment))
        if environment.reproduction_counters.births:
            break
    assert environment.reproduction_counters.births == 1
    return female, male, infos


@pytest.mark.parametrize("team", [PREY, PREDATOR])
def test_a_birth_is_counted_at_every_setting_and_paid_only_when_credited(
    team: str,
) -> None:
    """Stage A counts births and pays nothing; Stage B pays both parents in full.

    The two halves are the ``captures``/``capture_credit`` distinction exactly, and they
    exist for the same reason: Stage A is the **control**, so its births have to be
    measurable even though nothing is paid for them. A design that only recorded the
    payout would make the unpaid arm indistinguishable from an arm where the mechanism
    never fired.

    ``births`` lands on the mother alone, one per newborn, so a team's total equals the
    agents that joined it -- the same invariant that makes ``captures`` equal the prey
    that left it. The **credit** goes to both parents, undivided, because a carcass has
    finite mass and two parents of one offspring have each had one offspring.

    **Parametrised over both teams, because the line is written twice.**
    ``OFFSPRING_REWARD * events.offspring_credit`` appears in ``predator_reward`` and in
    ``prey_reward``, and this test anchored only to the Prey one -- so zeroing the
    Predator half left 376 tests passing while Predator births, which are real on these
    arms at 0.067-0.233 an episode, silently paid nothing. Two teams, one function each,
    and the payout is read out of the team's own reward function rather than out of a
    shared helper that could paper over the difference.
    """
    from src.envs.rewards import predator_reward, prey_reward

    reward_of = {PREDATOR: predator_reward, PREY: prey_reward}[team]

    control = _env(reproduction=_arm(offspring_credit=False))
    control.reset(seed=SEED)
    female, male, infos = _deliver(control, team)
    mother_id = control.world.agent_ids[female]
    father_id = control.world.agent_ids[male]
    assert infos[mother_id]["births"] == 1
    assert infos[father_id]["births"] == 0
    assert infos[mother_id]["offspring_credit"] == 0.0
    assert infos[father_id]["offspring_credit"] == 0.0

    treatment = _env(reproduction=_arm(offspring_credit=True))
    treatment.reset(seed=SEED)
    female, male, infos = _deliver(treatment, team)
    mother_id = treatment.world.agent_ids[female]
    father_id = treatment.world.agent_ids[male]
    assert infos[mother_id]["births"] == 1
    assert infos[father_id]["births"] == 0
    assert infos[mother_id]["offspring_credit"] == 1.0
    assert infos[father_id]["offspring_credit"] == 1.0

    # And it is worth a capture, to each of them, rather than a capture between them.
    assert OFFSPRING_REWARD == CAPTURE_REWARD
    paid = reward_of(
        treatment.world.agents[mother_id],
        treatment.world,
        RewardEvents(offspring_credit=1.0),
    )
    unpaid = reward_of(
        treatment.world.agents[mother_id], treatment.world, RewardEvents()
    )
    assert paid - unpaid == pytest.approx(OFFSPRING_REWARD)
    # The reward really did arrive through this team's own function, so a zeroed
    # coefficient in the other one cannot be what made the difference above.
    assert reward_of.__name__.startswith(team)


def test_a_dead_sire_is_not_paid_and_the_mother_still_is() -> None:
    """A father who died before the birth is credited nothing, and it is not an error.

    The same rule ``_apply_damage`` applies to a Predator that wounded a Prey and has
    since starved: its reward would land on a row that has left the episode. The mother
    is alive by construction -- birth resolution reads ``alive`` -- so a birth always
    has at least one recipient and the credit is never lost entirely.
    """
    environment = _env(reproduction=_arm(offspring_credit=True))
    environment.reset(seed=SEED)
    world = environment.world
    female, male = _pair_up(environment, PREY)
    world.energy[world.alive] = MAX_ENERGY
    environment.step(_rest(environment))
    assert int(world.sire[female]) == male

    world.alive[male] = False
    world.health[male] = 0.0
    infos: dict = {}
    for _ in range(ARM.gestation_steps + 3):
        world.energy[world.alive] = MAX_ENERGY
        *_, infos = environment.step(_rest(environment))
        if environment.reproduction_counters.births:
            break
    assert environment.reproduction_counters.births == 1
    mother_id = world.agent_ids[female]
    assert infos[mother_id]["offspring_credit"] == 1.0
    assert infos[mother_id]["births"] == 1
    assert world.agent_ids[male] not in infos


def test_the_offspring_reward_is_not_reachable_from_a_config_file() -> None:
    """``offspring_credit`` is a rule; ``OFFSPRING_REWARD`` is a price and stays
    committed.

    The line ``undivided_capture_credit`` already sits on, and the reason the staging
    lever is a boolean rather than a coefficient: a reward the trainer could reach from
    a YAML file invites tuning the objective until the curve rises, and this milestone
    has an obvious curve to tune -- the population.

    ``test_the_trainer_exposes_no_reward_coefficient`` covers this class already, by
    deriving the forbidden set from ``src.envs.rewards`` rather than listing it. This is
    the named instance, so that a future reader looking for reproduction finds it.
    """
    from src.algorithms.mappo import TrainerConfig

    names = {entry.name for entry in fields(TrainerConfig().reproduction)}
    assert "offspring_credit" in names
    assert not any("reward" in name for name in names)
    assert "offspring_reward" not in names


# --- The contract with everything above the arena -------------------------------


def test_a_newborn_joins_the_roster_without_acting_on_its_birth_step() -> None:
    """It gets an observation and nothing else, and the episode still ends on time.

    Three separate contracts, and each has a way of failing that nothing else would
    catch:

    * **It must get an observation**, or the next step raises a ``KeyError`` in every
      consumer, all of which read ``observations[agent_id]`` for whatever ``env.agents``
      holds after the step.
    * **It must not get a reward, a termination or an info**, because it was not alive
    for
      the step those describe. Handing it a ``PREY_SURVIVAL_REWARD`` for a step it did
      not live through would pay for existing rather than for surviving.
    * **It must not join on the truncation step.** The episode is over and nothing will
    be
      asked for an action, so appending it would drive ``env.agents`` non-empty and run
      the arena past ``max_cycles``. It is still alive, so it still counts in the
      end-of-episode population, which is the measure of thriving used here.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    female, _ = _pair_up(environment, PREY)
    before = set(environment.agents)
    for _ in range(ARM.gestation_steps + 3):
        world.energy[world.alive] = MAX_ENERGY
        observations, rewards, terminations, truncations, infos = environment.step(
            _rest(environment)
        )
        if environment.reproduction_counters.births:
            break
    child_id = world.agent_ids[int(np.flatnonzero(world.alive & ~world.spawned)[0])]
    assert child_id not in before
    assert child_id in observations
    assert child_id not in rewards
    assert child_id not in terminations
    assert child_id not in truncations
    assert child_id not in infos
    assert child_id in environment.agents
    # The other four dicts still agree with each other exactly, which is the invariant
    # this milestone could most easily have broken.
    assert set(rewards) == set(terminations) == set(truncations) == set(infos)
    assert set(observations) >= set(rewards)

    # A birth on the truncation step is a birth and not a participant.
    late = _env(max_cycles=ARM.gestation_steps + 1)
    late.reset(seed=SEED)
    world = late.world
    _pair_up(late, PREY)
    born_alive = 0
    while late.agents:
        world.energy[world.alive] = MAX_ENERGY
        late.step(_rest(late))
        born_alive = int(np.count_nonzero(world.alive & ~world.spawned))
    assert int(world.step) == ARM.gestation_steps + 1, int(world.step)
    assert late.reproduction_counters.births == 1
    assert born_alive == 1, "the newborn must still count in the closing population"
    assert not late.agents


def test_the_trainer_runs_a_reproduction_arena_end_to_end() -> None:
    """MAPPO needs no change: the buffers stay rectangular over the maximum roster.

    The architectural premise this milestone rests on, exercised rather than argued. The
    buffer is ``(capacity, n_team, ...)`` indexed by slot and ``n_team`` is the roster,
    so a newborn simply starts marking a row valid that was invalid before -- the same
    mechanism by which a dead agent stops marking one. Nothing in ``TeamRunner``,
    ``TeamRolloutBuffer`` or ``compute_gae`` learned about reproduction.

    The two widths are asserted against the **roster** rather than the live population,
    because that is the whole claim: they do not move when something is born.
    """
    import torch

    from src.algorithms.mappo import EnvConfig, MAPPOTrainer, PPOConfig, TrainerConfig
    from src.algorithms.mappo import TrainingConfig

    config = TrainerConfig(
        env=EnvConfig(max_cycles=60, arena_size=80.0),
        ppo=PPOConfig(hidden_dim=32, epochs=1, minibatches=2),
        training=TrainingConfig(
            iterations=1,
            episodes_per_iteration=2,
            baseline_episodes=1,
            eval_episodes=1,
            runs_root="runs_tmp_m9",
        ),
        identity=IdentityConfig(visible=False),
        reproduction=ARM,
    )
    trainer = MAPPOTrainer(config, device=torch.device("cpu"))
    assert len(trainer.env.possible_agents) == 24
    assert trainer.state_dim == obs.global_state_dim(24)
    assert trainer.runners[PREY].n_team == 16
    assert trainer.runners[PREDATOR].n_team == 8
    assert trainer.runners[PREY].buffer.observations.shape[1] == 16

    stats = trainer._run_episode(seed=SEED, store=True)
    assert stats.length > 0
    assert set(stats.births) == {PREDATOR, PREY}
    assert set(stats.live_agent_steps) == {PREDATOR, PREY}
    # A live agent-step count is bounded by the roster and by the episode, and it must
    # be strictly less than roster x length here because half the roster starts dormant.
    for team, runner in trainer.runners.items():
        steps = stats.live_agent_steps[team]
        assert 0 < steps < runner.n_team * stats.length, (team, steps)
    # Every valid slot in the buffer holds a transition from an agent that acted.
    for runner in trainer.runners.values():
        assert runner.buffer.position == stats.length
        assert bool(runner.buffer.valid[: stats.length].any())
    assert stats.mating_attempts >= 0


def test_the_identity_one_hot_cannot_encode_a_reproduction_roster() -> None:
    """A reproduction arm with room to grow **cannot** carry Milestone 8's identity
    block.

    This is a hard collision between two shipped milestones, it is not a defect in
    either, and it is pinned here because it constrains what any Milestone 9 arm can be
    measured in -- so a later reader does not conclude that identity was switched off by
    oversight.

    ``IDENTITY_DIM`` is 8, and ``WorldState`` refuses a team larger than it while the
    channel is visible, deliberately: wrapping would make two animals the same animal
    and an all-zero block would give an agent no identity in the channel that exists to
    identify it. The Prey team already **starts** at 8. So the moment a single dormant
    Prey row exists -- the minimum for Prey to reproduce at all -- the roster is 9 and
    the block cannot describe it.

    Three ways out, and the project's own convention decided it. Widening
    ``IDENTITY_DIM``
    would put permanently-zero columns in the default arena's observation; capping the
    Prey roster at 8 would make Prey reproduction impossible and void half the design,
    which
    is "reproduction on both sides". So a Milestone 9 arm declares ``visible=False``,
    exactly as the 32+64 throughput and balance arenas do and for the same stated reason
    -- the block cannot describe the arena. The cost is real and belongs in the report:
    an arm with dormant slots differs from the shipped default in two ways rather than
    one.
    """
    assert obs.IDENTITY_DIM == 8
    room = _arm(extra_predator_slots=1, extra_prey_slots=1)
    with pytest.raises(ValueError, match="identity"):
        ApexMatrixEnv(
            num_predators=4,
            num_prey=8,
            reproduction=room,
            identity=IdentityConfig(visible=True),
        ).reset(seed=SEED)
    # Predators alone would fit -- 4 live plus 4 dormant is exactly 8 -- so the
    # constraint is the Prey team's and it is unavoidable rather than a matter of
    # degree.
    predators_only = _arm(extra_predator_slots=4, extra_prey_slots=0)
    ApexMatrixEnv(
        num_predators=4,
        num_prey=8,
        reproduction=predators_only,
        identity=IdentityConfig(visible=True),
    ).reset(seed=SEED)
    # And with the channel declared absent the same arena builds, at the same width.
    environment = _env(reproduction=room)
    observations, _ = environment.reset(seed=SEED)
    assert next(iter(observations.values())).shape == (OBS_DIM,)
    block = next(iter(observations.values()))[
        obs.IDENTITY_START : obs.IDENTITY_START + obs.IDENTITY_DIM
    ]
    assert not block.any()


def test_the_reproduction_counters_reset_with_the_episode() -> None:
    """Totals belong to one episode, or every per-episode rate is silently cumulative.

    Cheap, and the failure it catches is not: counters that survived ``reset`` would
    make births per episode grow linearly with the number of episodes measured, which
    looks exactly like a population learning to reproduce.
    """
    environment = _env()
    environment.reset(seed=SEED)
    _pair_up(environment, PREY)
    _run(environment, ARM.gestation_steps + 3)
    assert environment.reproduction_counters.births >= 1
    assert environment.reproduction_counters.attempts > 0

    environment.reset(seed=SEED + 1)
    assert environment.reproduction_counters == ReproductionCounters()


def test_the_probe_replays_each_arm_in_its_own_reproduction_setting(
    tmp_path: Path,
) -> None:
    """``build_env`` resolves the reproduction block per run, not the shipped default.

    This is the direct descendant of the worst defect Milestone 7 turned up, and it is
    the fifth config block to have the same failure mode. With ``carcass=None`` every
    arm was replayed under the damage-weighted split, the whole suite stayed green, and
    the report completed at exit 0 with **both clauses of the discriminator firing** on
    two arms replayed in the arena the milestone existed to change. That is the only
    defect this project has found that would have manufactured a headline rather than
    understating one.

    With ``reproduction=None`` a reproduction arm would be replayed with a roster of 12
    where it trained with 24, no sex in the observation, and no pregnancy penalty -- so
    every population column would be measured in an arena where population is not a
    state variable. The test can only fail on a run whose block **differs** from the
    default, which is why the fixture writes one that does.
    """
    from scripts.viewer_behaviour_probe import build_env

    run = tmp_path / "m9_arm" / "seed0"
    run.mkdir(parents=True)
    arm = _arm(offspring_credit=True, gestation_steps=17, pregnant_speed_scale=0.55)
    summary = {
        "config": {
            "env": {
                "num_predators": 4,
                "num_prey": 8,
                "num_obstacles": 6,
                "num_food": 14,
                "max_cycles": 200,
                "arena_size": 80.0,
            },
            "ppo": {},
            # Every block ``build_env`` resolves is written here, and the reason is the
            # four that DEFAULT, not the two that refuse. It resolves six -- ``env``,
            # ``metabolism``, ``traits``, ``carcass``, ``identity``, ``reproduction``
            # -- and only ``env`` and ``metabolism`` raise on an absent one. The other
            # four silently return their dataclass defaults, which is the Milestone 7
            # defect's exact precondition: the suite stays green while the arm is
            # replayed in an arena nobody chose. A resolver that raises is the safe
            # case; the test would die loudly. ``ppo`` is not in the six -- it refuses
            # an absent block too, but ``build_env`` never calls it. Measured over all
            # six.
            "metabolism": {
                entry.name: getattr(MetabolismConfig(), entry.name)
                for entry in fields(MetabolismConfig)
            },
            "traits": {
                entry.name: getattr(TraitConfig(), entry.name)
                for entry in fields(TraitConfig)
            },
            "carcass": {
                entry.name: getattr(CarcassConfig(), entry.name)
                for entry in fields(CarcassConfig)
            },
            "identity": {"visible": False},
            "reproduction": {
                entry.name: getattr(arm, entry.name) for entry in fields(arm)
            },
        }
    }
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    environment = build_env(str(run))
    assert environment.reproduction == arm
    assert environment.reproduction != ReproductionConfig()
    # And the resolved block reached the arena rather than only the attribute: the
    # roster is the treatment's, not the default's.
    environment.reset(seed=SEED)
    assert len(environment.possible_agents) == 24
    assert int(np.count_nonzero(environment.world.dormant)) == 12


def test_an_incomplete_reproduction_block_is_refused(tmp_path: Path) -> None:
    """A partial block is a disagreement about the arena, not a pre-Milestone-9 run.

    The asymmetry that makes ``resolve_reproduction_config`` safe. An **absent** block
    describes exactly one arena -- no sex, no dormant rows, no pregnancy -- so it may be
    resolved to the defaults. A block that is *present but short* was written by a build
    that knew about reproduction, so a missing field is a build disagreeing with this
    one and describes no arena at all. Filling it in from the defaults would replay a
    run under settings it never trained with, silently.
    """
    from src.visualization.run_loader import RunConfigError, resolve_reproduction_config

    run = tmp_path / "partial" / "seed0"
    run.mkdir(parents=True)
    block = {entry.name: getattr(ARM, entry.name) for entry in fields(ARM)}
    dropped = block.pop("gestation_steps")
    assert dropped == ARM.gestation_steps
    (run / "summary.json").write_text(
        json.dumps({"config": {"reproduction": block}}), encoding="utf-8"
    )
    with pytest.raises(RunConfigError, match="gestation_steps"):
        resolve_reproduction_config(run)

    # An absent block is the retired arena, and that is the whole asymmetry.
    empty = tmp_path / "absent" / "seed0"
    empty.mkdir(parents=True)
    (empty / "summary.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    assert resolve_reproduction_config(empty) == ReproductionConfig()


def test_a_dormant_roster_does_not_move_the_seeded_layout() -> None:
    """A reproduction arm runs the **same** held-out layouts as every arm before it.

    Not a nicety. Every figure in this project is measured on twelve seeded layouts, and
    the whole of the paired-evaluation discipline is that the same arenas are compared
    and only the policy or the rule differs. ``ApexMatrixEnv.reset`` consumes one
    generator in order -- obstacles, then agent spawns, then food -- so sampling a
    position for each
    **dormant** row would shift every food node in every arm with room to grow, and a
    Milestone 9 arm would silently be measured on different arenas from its own
    controls.

    The bit-identity test above cannot catch that, because the default arena has no
    dormant rows in it and the loop it walks is the same either way. This is the test
    that
    can: a roster twice the size, on the same seed, against the default arena's layout.
    """
    plain = _env(reproduction=ReproductionConfig())
    plain.reset(seed=SEED)
    grown = _env()
    grown.reset(seed=SEED)
    assert len(grown.possible_agents) == 2 * len(plain.possible_agents)

    np.testing.assert_array_equal(
        grown.world.obstacle_positions, plain.world.obstacle_positions
    )
    np.testing.assert_array_equal(
        grown.world.obstacle_radii, plain.world.obstacle_radii
    )
    np.testing.assert_array_equal(
        grown.world.food_positions, plain.world.food_positions
    )
    # And the living agents spawn where they always did, row for row, because the
    # dormant rows are drawn for at all.
    live = np.flatnonzero(grown.world.alive)
    assert live.size == len(plain.possible_agents)
    np.testing.assert_array_equal(grown.world.positions[live], plain.world.positions)
    np.testing.assert_array_equal(
        grown.world.orientations[live], plain.world.orientations
    )
    # A dormant row holds the origin and a zero facing, and nothing reads either.
    assert not grown.world.positions[grown.world.dormant].any()
    assert not grown.world.orientations[grown.world.dormant].any()


def test_the_critic_can_represent_sex_and_a_pregnancy() -> None:
    """The centralized state carries both, for the reason Milestone 3c gave it health.

    A state the critic cannot represent is a state it cannot value, so the advantage the
    actor trains on would carry no signal about the mechanic. That is not an analogy to
    Milestone 3c, it is the same defect: before 3c the critic could not tell an arena
    with a nearly dead Prey in it from one without, so it could not value the state a
    Predator creates by wounding, and "packs did not emerge" was a claim about
    unobservable information.

    A pregnant female is exactly that shape of state here. She is slower, she is easier
    prey, and she is about to pay ``OFFSPRING_REWARD`` to two agents -- and a value
    function blind to it would price the step before a birth identically to any other.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    female, _ = _pair_up(environment, PREY)
    world.pregnant[female] = True
    world.gestation[female] = ARM.gestation_steps // 2

    width = obs.GLOBAL_STATE_PER_AGENT
    state = environment.state()
    rows = np.flatnonzero(world.alive)
    block = state[: len(world.agent_ids) * width].reshape(-1, width)
    # Sex, on the same signed scale the actor reads, per living roster row.
    np.testing.assert_allclose(block[rows, 7], world.sex[rows])
    assert set(np.round(block[rows, 7], 6).tolist()) == {SEX_FEMALE, SEX_MALE}
    # Gestation, normalized by its own configured length.
    assert block[female, 8] == pytest.approx(0.5)
    assert not block[np.setdiff1d(rows, [female]), 8].any()

    # And it moves: conceiving has to change the state the critic is regressing on.
    world.pregnant[female] = False
    world.gestation[female] = 0
    assert not np.array_equal(state, environment.state())


def test_a_newborn_does_not_inherit_a_poisoned_dormant_row() -> None:
    """Clearing a dormant row's damage attribution at a birth is load-bearing.

    ``_activate_slot`` writes fields a dormant row already holds the right value in, and
    the mutation audit is what made the reason concrete: with no recycling, a dormant
    row's ``damage_dealt`` really is zero, so ``= 0.0`` and ``+= 0.0`` are the same
    thing and the clearing is untestable as written. That is not an argument for
    removing it; it is an argument for a test that says what the clearing protects
    against, which is any future path that writes to a row before it is born into.

    So the dormant rows are **poisoned first**. If the clearing were dropped, a newborn
    Prey would arrive carrying standing damage from a Predator that never touched it,
    and that Predator would be paid a whole ``CAPTURE_REWARD`` the first time the
    newborn died of anything.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    female, _ = _pair_up(environment, PREY)
    predator = int(world.team_rows(PREDATOR)[0])

    dormant = np.flatnonzero(world.dormant)
    world.damage_dealt[predator, dormant] = 37.0
    world.damage_dealt[dormant, :] = 11.0
    poisoned = world.damage_dealt.copy()

    for _ in range(ARM.gestation_steps + 3):
        world.energy[world.alive] = MAX_ENERGY
        environment.step(_rest(environment))
        if environment.reproduction_counters.births:
            break
    child = int(np.flatnonzero(world.alive & ~world.spawned)[0])
    assert poisoned[predator, child] == 37.0, "the poison never reached the slot"
    assert not world.damage_dealt[child, :].any()
    assert not world.damage_dealt[:, child].any()
    # And the rows that were NOT born into still hold the poison, so the clearing is per
    # slot rather than a blanket reset that would have passed this test for free.
    untouched = np.flatnonzero(world.dormant)
    assert untouched.size
    assert (world.damage_dealt[predator, untouched] == 37.0).all()


def test_a_mother_who_dies_mid_gestation_delivers_nothing() -> None:
    """Birth resolution reads ``alive``, so a corpse cannot deliver.

    Two things would break if it did not, and neither would raise. The reward would be
    paid to a row that has left the episode -- the same defect ``_apply_damage`` refuses
    for a starved contributor -- and a dormant slot would be spent on an offspring with
    no living parent, which is a roster row lost to an event that did not happen.
    """
    environment = _env(reproduction=_arm(offspring_credit=True))
    environment.reset(seed=SEED)
    world = environment.world
    female, _ = _pair_up(environment, PREY)
    world.energy[world.alive] = MAX_ENERGY
    environment.step(_rest(environment))
    assert bool(world.pregnant[female])

    dormant_before = int(np.count_nonzero(world.dormant))
    world.alive[female] = False
    world.health[female] = 0.0
    for _ in range(ARM.gestation_steps + 5):
        world.energy[world.alive] = MAX_ENERGY
        if not environment.agents:
            break
        environment.step(_rest(environment))
    counters = environment.reproduction_counters
    assert counters.births == 0, counters
    assert counters.failed_births == 0, counters
    assert int(np.count_nonzero(world.dormant)) == dormant_before
    # Her pregnancy is still recorded on the row, which is a fact about a corpse rather
    # than a pending birth -- and ``build_global_state`` zeroes it, so nothing values
    # it.
    assert bool(world.pregnant[female])
    width = obs.GLOBAL_STATE_PER_AGENT
    assert environment.state()[female * width + 8] == 0.0


def test_a_sire_who_dies_inside_the_birth_step_is_not_paid() -> None:
    """The liveness check on a parent is not redundant with the ``in events`` check.

    A window of exactly one step wide, and the mutation audit is what found that nothing
    else covered it. A sire who died on an **earlier** step is already absent from
    ``events`` -- it is keyed by the agents alive at the start of the step -- so
    dropping the ``alive`` test looks harmless. A sire who was alive when the step began
    and starved inside the physics loop **is** in ``events`` while being dead by the
    time births resolve, and that is the only case the check exists for.

    Paying him would put a reward on a row that has left the episode: it would be summed
    into the team return, and into the buffer slot of an agent whose transitions ended.
    """
    environment = _env(reproduction=_arm(offspring_credit=True))
    environment.reset(seed=SEED)
    world = environment.world
    female, male = _pair_up(environment, PREY)
    world.energy[world.alive] = MAX_ENERGY
    environment.step(_rest(environment))
    assert int(world.sire[female]) == male
    male_id = world.agent_ids[male]

    infos: dict = {}
    for _ in range(ARM.gestation_steps + 3):
        world.energy[world.alive] = MAX_ENERGY
        # One step short of the birth, put the sire where starvation will take him
        # inside this step's physics loop: energy at zero and health under one tick of
        # the drain.
        if int(world.gestation[female]) == ARM.gestation_steps - 1:
            world.energy[male] = 0.0
            world.health[male] = 0.5
        *_, infos = environment.step(_rest(environment))
        if environment.reproduction_counters.births:
            break
    assert environment.reproduction_counters.births == 1
    # He was alive when the step began -- so he has an info, and it says he starved --
    # and dead when the birth resolved.
    assert male_id in infos, "the sire died too early for this test to mean anything"
    assert infos[male_id]["starved"] is True
    assert not bool(world.alive[male])
    assert infos[male_id]["offspring_credit"] == 0.0
    # And the mother is still paid, so the credit is not lost, only the dead half of it.
    mother_id = world.agent_ids[female]
    assert infos[mother_id]["offspring_credit"] == 1.0
    assert infos[mother_id]["births"] == 1


def test_two_females_cannot_claim_one_male_on_the_same_step() -> None:
    """Mate contention is resolved by row, once, and the loser is counted as refused.

    Grazing's rule exactly: the lower-row claimant gets it and the other has no second
    choice. Two things would go wrong silently without it, and the mutation audit found
    that nothing else covered either -- both branches are unreachable in an ordinary
    rollout, so the refusal breakdown's own sum test never exercised them.

    Without the claim, **one male fathers every offspring on the step**, at one
    ``mating_energy_cost`` rather than one per mating, so a birth would stop being paid
    for
    -- the third route to energy appearing out of nothing. Without the count, the
    breakdown stops summing to the attempt total and stops being an exhaustive account
    of every chance the arena had.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    prey = world.team_rows(PREY)
    females = prey[world.sex[prey] == SEX_FEMALE]
    male = int(prey[world.sex[prey] == SEX_MALE][0])
    assert females.size >= 2, "this seed has too few females for a contention test"
    first, second = int(females[0]), int(females[1])
    # Both females exactly on the one male, so he is each of their nearest candidate.
    world.positions[[first, second]] = world.positions[male]
    world.energy[world.alive] = MAX_ENERGY
    world.mating_cooldown[:] = 0
    before = float(world.energy[male])

    environment.step(_rest(environment))
    counters = environment.reproduction_counters
    assert counters.matings == 1, counters
    assert counters.refused_taken == 1, counters
    assert counters.attempts == counters.matings + counters.refused_taken + (
        counters.refused_pregnant + counters.refused_energy + counters.refused_cooldown
    )
    # Exactly one of them is carrying, and it is the lower row.
    assert bool(world.pregnant[first])
    assert not bool(world.pregnant[second])
    assert int(world.sire[first]) == male
    assert int(world.sire[second]) == -1
    # And he paid once, not twice -- which is what stops a birth minting energy.
    paid = before - float(world.energy[male])
    assert paid < 2.0 * ARM.mating_energy_cost
    assert paid > ARM.mating_energy_cost


# --- The replay tools, and the width they guessed at ---------------------------


def test_a_milestone_9_checkpoint_loads_at_its_own_roster_width() -> None:
    """``tests/fixtures/arms/m9_stage_a/seed0`` loads: its critic is 224 wide, not 116.

    The committed checkpoint, deliberately, and not a synthetic one. Every replay tool
    defaulted the centralized state's width to ``num_predators + num_prey`` -- the LIVE
    population, 12 -- where the trainer built it from ``len(possible_agents)``, the
    roster, 24. So ``global_state_dim`` came out at 116 against the saved 224 and
    ``_check_widths`` refused the run with a message telling the reader that a Milestone
    9 checkpoint predates Milestone 9, which is worse than a bare failure. No M9 run
    could be replayed, watched or probed by anything.

    A synthetic 24-row fixture would have passed before the fix as easily as after it:
    the defect is only visible on a run whose roster and live population DIFFER, and the
    two committed arms are the only such runs that exist. That is why this test loads a
    real committed checkpoint rather than building a synthetic one in ``tmp_path``.
    """
    import torch

    from src.visualization.run_loader import load_team_policies, resolve_roster_size

    run = fixtures.arm("m9_stage_a")
    assert (run / "checkpoint.pt").is_file(), run

    # The two numbers the bug confused, named apart.
    live = 4 + 8
    assert resolve_roster_size(run) == 24
    assert resolve_roster_size(run) != live

    policies = load_team_policies(run, device=torch.device("cpu"))
    assert set(policies) == {PREDATOR, PREY}
    for team, policy in policies.items():
        assert int(policy.critic.trunk[0].weight.shape[1]) == obs.global_state_dim(
            24
        ), team
        assert int(policy.actor.trunk[0].weight.shape[1]) == OBS_DIM, team
    # And the width the tools used to pass is genuinely the wrong one, so the assertion
    # above is not passing for free.
    with pytest.raises(Exception, match="224-wide centralized state"):
        load_team_policies(run, num_agents=live, device=torch.device("cpu"))


def test_the_watcher_replays_a_reproduction_arm_in_its_own_arena() -> None:
    """``scripts.watch`` reads the roster, the identity channel and the roster's rules.

    Two halves, and the second only became reachable when the first was fixed. The
    **width**: ``watch.py`` passed ``num_predators + num_prey`` explicitly, so the M9
    arms were refused before anything else could go wrong. The **arena**: it built its
    ``ApexMatrixEnv`` with no ``identity`` and no ``reproduction`` block at all, so
    correcting the width alone would have replayed an arm that trained with the identity
    channel OFF and 12 dormant slots under the shipped defaults -- channel on, roster
    12, nothing able to be born. A refusal would have become a silent wrong-arena
    replay, which is the same class as the worst defect this project has had.

    Read out of the module's own source rather than by opening a window: ``main`` blocks
    on Pygame, and what is being pinned is which resolver feeds which argument.
    """
    import inspect

    from scripts import watch

    source = inspect.getsource(watch.main)
    assert "num_agents=resolve_roster_size(arguments.run)" in source
    assert "num_predators + env_config.num_prey" not in source
    for line in ("identity=identity,", "reproduction=reproduction,"):
        assert line in source, line
    assert "resolve_identity_config(arguments.run)" in source
    assert "resolve_reproduction_config(arguments.run)" in source


# --- The refusal breakdown: which cause, and where the number ends up ----------


def _scatter(environment: ApexMatrixEnv) -> None:
    """Put every live agent out of every other agent's ``mating_range``, and unready.

    The refusal breakdown is accumulated over the whole arena, so a test that wants to
    read one refusal has to start from an arena that produces none. A 12 m grid
    against a 4 m range separates every pair; energy at zero and a live cooldown makes
    every female
    unready, so ``ready_without_partner`` stays at zero too and nothing but the pair the
    test builds can contribute.
    """
    world = environment.world
    for index, row in enumerate(np.flatnonzero(world.alive)):
        world.positions[row] = (6.0 + 12.0 * (index % 6), 6.0 + 12.0 * (index // 6))
    world.energy[:] = 0.0
    world.mating_cooldown[:] = 5
    world.pregnant[:] = False
    world.gestation[:] = 0
    world.sire[:] = -1


def _two_females_and_a_male(environment: ApexMatrixEnv) -> tuple[int, int, int]:
    """Return ``(lower-row female, higher-row female, male)`` of the Prey team."""
    world = environment.world
    rows = world.team_rows(PREY)
    females = rows[world.sex[rows] == SEX_FEMALE]
    males = rows[world.sex[rows] == SEX_MALE]
    assert females.size >= 2 and males.size >= 1, "seed cannot build this case"
    return int(females[0]), int(females[1]), int(males[0])


@pytest.mark.parametrize(
    "case,cause",
    [
        ("she is pregnant", "refused_pregnant"),
        ("she has not eaten", "refused_energy"),
        ("he has not eaten", "refused_energy"),
        ("she is on cooldown", "refused_cooldown"),
        ("he is on cooldown", "refused_cooldown"),
    ],
)
def test_a_refusal_is_attributed_to_the_one_predicate_that_binds(
    case: str, cause: str
) -> None:
    """Each case leaves exactly one predicate false, and exactly that counter moves.

    The existing breakdown test asserts that the four causes plus ``matings`` **sum** to
    the attempt count and that at least two of them are nonzero. That is a real property
    and it is the wrong one to stop at: collapsing ``_count_refusal``'s energy branch so
    every non-pregnant refusal reports as a cooldown keeps the sum exact, keeps two
    branches nonzero, and leaves 376 tests passing. The fifteen-line docstring defending
    the precedence order was defended by nothing.

    So each case here is built from an arena where **nothing else can contribute** --
    see ``_scatter`` -- with one female, one male in range, and one predicate turned
    off. The
    counter that must move is named in the parameter, and every other counter must stay
    at zero, which is what makes the attribution tested rather than the total.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    _scatter(environment)
    female, _, male = _two_females_and_a_male(environment)
    world.positions[male] = world.positions[female]
    # The state every case starts from: both fed, both off cooldown, and she is not
    # pregnant.
    # A case is then one field away from a mating, so the predicate under test is the
    # only one that can be the cause.
    world.energy[[female, male]] = MAX_ENERGY
    world.mating_cooldown[[female, male]] = 0
    if case == "she is pregnant":
        world.pregnant[female] = True
    elif case == "she has not eaten":
        world.energy[female] = ARM.mating_energy - 1.0
    elif case == "he has not eaten":
        world.energy[male] = ARM.mating_energy - 1.0
    elif case == "she is on cooldown":
        world.mating_cooldown[female] = 3
    else:
        world.mating_cooldown[male] = 3

    environment._resolve_matings({})
    counters = environment.reproduction_counters
    assert counters.attempts == 1, counters
    assert counters.matings == 0, counters
    moved = {
        name: value
        for name, value in vars(counters).items()
        if name != "attempts" and value
    }
    assert moved == {cause: 1}, moved

    # And the arena really was one field away from a mating, or the case above proves
    # nothing about which predicate bound.
    clean = _env()
    clean.reset(seed=SEED)
    _scatter(clean)
    other_female, _, other_male = _two_females_and_a_male(clean)
    clean.world.positions[other_male] = clean.world.positions[other_female]
    clean.world.energy[[other_female, other_male]] = MAX_ENERGY
    clean.world.mating_cooldown[[other_female, other_male]] = 0
    clean._resolve_matings({})
    assert clean.reproduction_counters.matings == 1
    assert clean.reproduction_counters.attempts == 1


def test_a_cooldown_refusal_is_not_reported_as_energy_after_a_rival_mated() -> None:
    """The attribution has to read the snapshot the decision read.

    ``_resolve_matings`` evaluates ``energy >= mating_energy`` once, before resolving
    contention, and eligibility is decided from that. ``_count_refusal`` used to read
    ``world.energy`` **live**, so a mating earlier in the same step -- which charges
    both parents ``mating_energy_cost`` -- could push the only in-range male below the
    threshold *after* the refusal it caused had already been decided on other grounds.
    The female here is refused on her own cooldown and was reported as energy.

    The sum invariant holds either way, which is why nothing caught it: the attempt
    still landed in exactly one bucket. It was the wrong bucket, and this breakdown is
    the one
    instrument the milestone has for asking *why* a birth rate moved.

    The male's energy is chosen so the charge crosses the threshold: 70 is above
    ``mating_energy`` 60 and 70 - 25 is below it. At full energy the defect is
    invisible.
    """
    environment = _env()
    environment.reset(seed=SEED)
    world = environment.world
    _scatter(environment)
    first, second, male = _two_females_and_a_male(environment)
    world.positions[[first, second, male]] = world.positions[male]
    world.energy[[first, second]] = MAX_ENERGY
    world.mating_cooldown[[first, second, male]] = 0
    # She is refused for exactly one reason, and it is not energy.
    world.mating_cooldown[second] = 3
    world.energy[male] = ARM.mating_energy + 10.0
    assert world.energy[male] - ARM.mating_energy_cost < ARM.mating_energy

    environment._resolve_matings({})
    counters = environment.reproduction_counters
    assert counters.attempts == 2, counters
    assert counters.matings == 1, counters
    assert counters.refused_cooldown == 1, counters
    assert counters.refused_energy == 0, counters
    # And the charge really did cross the threshold, or the live read would have agreed
    # with the snapshot and this test would pass against the defect.
    assert float(world.energy[male]) < ARM.mating_energy
    assert bool(world.pregnant[first])
    assert not bool(world.pregnant[second])


def test_the_refusal_breakdown_reaches_the_run_summary() -> None:
    """All five causes survive ``EpisodeStats`` -> ``_aggregate`` -> ``summary.json``.

    The refusal breakdown was part of the design and the arena accumulated it from the
    start, but none of ``refused_pregnant``, ``refused_energy``, ``refused_cooldown``,
    ``refused_taken`` or ``ready_without_partner`` reached any artifact. So the only
    instrument that could test *why* a birth rate moved existed inside a single episode
    and was discarded at its end, and the milestone's mechanism question had to be
    answered out of band.

    The trainer is run for real rather than stubbed, because the three hops are the
    point: a field on ``EpisodeStats`` that ``_aggregate`` does not read is exactly as
    absent as one the arena never counted.
    """
    import torch

    from src.algorithms.mappo import (
        METRIC_COLUMNS,
        EnvConfig,
        MAPPOTrainer,
        PPOConfig,
        TrainerConfig,
        TrainingConfig,
        _aggregate,
    )

    causes = (
        "refused_pregnant",
        "refused_energy",
        "refused_cooldown",
        "refused_taken",
        "ready_without_partner",
    )
    for cause in causes:
        assert f"{cause}_per_episode" in METRIC_COLUMNS, cause

    config = TrainerConfig(
        env=EnvConfig(max_cycles=60, arena_size=80.0),
        ppo=PPOConfig(hidden_dim=32, epochs=1, minibatches=2),
        training=TrainingConfig(
            iterations=1,
            episodes_per_iteration=2,
            baseline_episodes=1,
            eval_episodes=1,
            runs_root="runs_tmp_m9",
        ),
        identity=IdentityConfig(visible=False),
        reproduction=ARM,
    )
    trainer = MAPPOTrainer(config, device=torch.device("cpu"))
    # Layout seed 1 rather than ``SEED``: this test is worthless unless the episode
    # actually refuses somebody, and on 4242 an untrained policy never brings two Prey
    # of opposite sex within 4 m in 60 steps -- every counter is zero and every equality
    # below holds against nothing. 1 produces 26 attempts, one mating and two live
    # refusal causes.
    stats = trainer._run_episode(seed=1, store=False)
    counters = trainer.env.reproduction_counters
    for cause in causes:
        assert getattr(stats, cause) == getattr(counters, cause), cause

    rolled = _aggregate([stats])
    for cause in causes:
        assert rolled[cause] == float(getattr(counters, cause)), cause
    # The breakdown is only evidence while it partitions the attempts, and that has to
    # hold on the aggregate as well as inside a step.
    assert rolled["mating_attempts"] == pytest.approx(
        rolled["matings"]
        + rolled["refused_pregnant"]
        + rolled["refused_energy"]
        + rolled["refused_cooldown"]
        + rolled["refused_taken"]
    )
    # A rollout that refused nothing would make every assertion above vacuous.
    assert rolled["mating_attempts"] > 0
    assert sum(rolled[cause] for cause in causes[:4]) > 0
    # And the fifth, whose whole point is that it sits OUTSIDE that sum.
    assert rolled["ready_without_partner"] > 0


# --- Generations, and the order the two resolvers run in -----------------------


def test_the_generations_metric_counts_the_born_and_not_the_spawned() -> None:
    """``newborn_survivors`` is the newborns still alive, not the starters still alive.

    Inverting ``~world.spawned`` to ``world.spawned`` in ``MAPPOTrainer._run_episode``
    left 376 tests passing. That column is the ``newborn`` field of the staging table
    and the one number in this milestone that says whether reproduction produced
    anything *lasting* rather than anything at all -- under the inversion it reports the
    surviving members of the starting population, which on these arms is a larger number
    that moves the same way, so no reader would have noticed.

    The two masks are only distinguishable on a rollout that has **both** a surviving
    newborn and a surviving spawned agent, and the discriminator is the bound: a team's
    newborn survivors cannot exceed that team's births. On layout seed 10 the Prey team
    has 2 births with 5 spawned Prey still alive, so the inversion reports 5 against a
    bound of 2; across both teams it reports 7 born survivors where 2 were born, which
    is exactly the spawned-survivor total the second assertion holds it apart from.

    Uniform-random actions rather than the policy's, and a 5 step gestation against the
    shipped 40, for one reason each: ``random_actions`` draws from the trainer's own
    seeded NumPy generator so a fresh trainer reproduces this episode exactly, where
    ``policy.act`` draws from the process-wide torch generator and the outcome then
    depends on how many episodes ran before it. The short gestation is so a birth fits
    inside a short episode. This is a test of the metric, not of how often the committed
    arms reproduce.
    """
    import torch

    from src.algorithms.mappo import (
        EnvConfig,
        MAPPOTrainer,
        PPOConfig,
        TrainerConfig,
        TrainingConfig,
    )

    config = TrainerConfig(
        env=EnvConfig(max_cycles=120, arena_size=80.0),
        ppo=PPOConfig(hidden_dim=32, epochs=1, minibatches=2),
        training=TrainingConfig(
            iterations=1,
            episodes_per_iteration=1,
            baseline_episodes=1,
            eval_episodes=1,
            runs_root="runs_tmp_m9",
        ),
        identity=IdentityConfig(visible=False),
        reproduction=_arm(gestation_steps=5, mating_energy=30.0, mating_cooldown=10),
    )
    trainer = MAPPOTrainer(config, device=torch.device("cpu"))
    stats = trainer._run_episode(seed=10, store=False, random_actions=True)
    world = trainer.env.world

    born_and_alive = 0
    spawned_and_alive = 0
    for team in (PREDATOR, PREY):
        rows = world.team_rows(team, alive_only=False)
        # A newborn survivor is a survivor that was BORN, so it is bounded by the births
        # this team recorded. The inverted mask counts the starting population instead
        # and breaks that bound on both teams at once.
        assert stats.newborn_survivors[team] <= stats.births[team], team
        assert stats.newborn_survivors[team] <= stats.survivors[team], team
        born_and_alive += stats.newborn_survivors[team]
        spawned_and_alive += int(
            np.count_nonzero(world.alive[rows] & world.spawned[rows])
        )

    # Both masks are non-empty and they disagree, or the bound above is satisfied by an
    # arena in which the two are the same set.
    assert born_and_alive > 0, stats.newborn_survivors
    assert spawned_and_alive > 0
    assert born_and_alive != spawned_and_alive


def test_a_newborn_is_a_participant_on_its_own_birth_step() -> None:
    """Births before matings, and this is what that ordering actually decides.

    ``_resolve_reproduction``'s docstring credited the ordering with preventing a
    same-step re-conception by the mother, and swapping the two calls left 376 tests
    passing -- correctly, because the swap really is neutral for that: under the
    opposite order she is still pregnant when the predicate runs and ``~world.pregnant``
    blocks her just as completely. The old wording named a concern the order does not
    control.

    What it does control is whether a newborn exists during the mating resolution of its
    own birth step. Resolving births first puts it in ``team_rows`` immediately, so it
    is ranked as a neighbour, counted in the refusal breakdown, and -- if its
    ``newborn_energy`` reaches ``mating_energy`` -- able to mate that step.

    ``mating_energy`` is lowered to 40 here **precisely to make the ordering
    observable**: on the committed arms a newborn holds 50 against a threshold of 60 and
    cannot mate on its birth step, so the arms are not affected either way and this is a
    test of the resolver's order rather than a report of their behaviour. Layout seed
    4242 puts the newborn on its mother -- ``_activate_slot`` guarantees that -- and
    draws it female, with the sire still fed and off cooldown beside her.
    """
    arm = _arm(mating_energy=40.0)
    environment = _env(reproduction=arm)
    environment.reset(seed=SEED)
    world = environment.world
    female, male = _pair_up(environment, PREY)
    counters = environment.reproduction_counters
    for _ in range(arm.gestation_steps + 3):
        world.energy[world.alive] = MAX_ENERGY
        environment.step(_rest(environment))
        if counters.births:
            break
    assert counters.births == 1

    born = np.flatnonzero(world.alive & ~world.spawned)
    assert born.size == 1
    child = int(born[0])
    # The premises the ordering claim rests on, stated rather than assumed.
    assert float(world.sex[child]) == SEX_FEMALE
    assert arm.newborn_energy >= arm.mating_energy
    assert not (world.positions[child] - world.positions[female]).any()

    # And the consequence: two matings on the birth step, the second one hers. With
    # matings resolved first she does not exist yet, the count stays at 1, and she
    # conceives a step later.
    assert counters.matings == 2, counters
    assert bool(world.pregnant[child])
    assert float(world.energy[child]) == pytest.approx(
        arm.newborn_energy - arm.mating_energy_cost
    )
    # The mother is blocked from re-conceiving, and under THIS order it is the cooldown
    # that blocks her rather than the pregnancy -- which is the distinction the
    # corrected docstring turns on.
    assert not bool(world.pregnant[female])
    assert int(world.mating_cooldown[female]) == arm.mating_cooldown
    assert world.agent_ids[male] in environment.agents


def test_the_pregnancy_predation_instrument_splits_a_real_replay(monkeypatch) -> None:
    """The column the milestone needed and shipped without.

    ``scripts.m9_pregnancy_predation`` replays a committed arm and tallies predation
    deaths and live agent-steps for female Prey, split by whether she was carrying at
    the START of the step -- which is the state she was in while the strike resolved.
    What is pinned here is the instrument, not the answer: the denominators have to be
    non-empty and disjoint, and the pregnant denominator has to be the small one,
    because a pregnancy lasts 40 steps of a 200 step episode and only some females ever
    conceive.

    Three layouts rather than 30, because this is a test and the script's own run is the
    measurement. It cannot run at all unless the roster width is fixed, which is a
    second thing it pins: ``load_team_policies`` on a Milestone 9 checkpoint.
    """
    from scripts import m9_pregnancy_predation as instrument

    monkeypatch.setattr(instrument, "EPISODES", 3)
    tally = instrument.measure(fixtures.arm("m9_stage_a"))

    assert tally["pregnant_steps"] > 0, tally
    assert tally["other_steps"] > tally["pregnant_steps"], tally
    # Deaths are bounded by the steps they were drawn from, on both sides, or the two
    # tallies are not counting the same population.
    assert 0 <= tally["pregnant_deaths"] <= tally["pregnant_steps"], tally
    assert 0 < tally["other_deaths"] <= tally["other_steps"], tally
    # And a rate on an empty denominator is nan rather than zero, because "no pregnant
    # female was ever alive" and "none was ever eaten" are different readings.
    assert instrument.rate(0, 0) != instrument.rate(0, 1)
    assert np.isnan(instrument.rate(0, 0))
    assert instrument.rate(2, 1000) == pytest.approx(2.0)


@pytest.mark.arms
@pytest.mark.skipif(not fixtures.grid_is_present(), reason=fixtures.skip_reason())
def test_the_stage_report_refuses_an_arm_whose_identity_channel_is_on() -> None:
    """It asserts the channel is OFF, not merely that the two arms agree about it.

    ``check_one_variable`` compared the arms' identity blocks to each other, which both
    being ON satisfies exactly as well as both being off. So the report established that
    the arms agreed without establishing what they agreed on, while printing a table
    whose every row is two variables away from any pre-Milestone-9 arm -- the
    reproduction block and the forced ``identity.visible: false`` -- and saying only
    that it was one.

    The decision is not being revisited: ``IDENTITY_DIM`` is 8, the Prey team starts at
    8, and one dormant Prey row makes Milestone 8's one-hot unable to describe the
    roster. What is pinned here is that the report cannot print its table for an arm
    where the channel is on without saying so.
    """
    import copy

    from scripts.m9_stage_report import ARMS, SEEDS, summary

    a, b = summary(ARMS[0], SEEDS[0]), summary(ARMS[1], SEEDS[0])
    # The committed arms pass, which is the premise. If they did not, the assertion
    # below would be passing for the wrong reason.
    from scripts.m9_stage_report import check_one_variable

    check_one_variable(a, b, SEEDS[0])
    assert a["config"]["identity"] == {"visible": False}

    # Both arms switched ON, which is exactly the case the old block-equality check
    # accepted: the two agree, and they agree on the wrong value.
    left, right = copy.deepcopy(a), copy.deepcopy(b)
    left["config"]["identity"]["visible"] = True
    right["config"]["identity"]["visible"] = True
    with pytest.raises(AssertionError, match="identity.visible"):
        check_one_variable(left, right, SEEDS[0])

    # And one arm switched is still caught by the older check, on the block rather than
    # on the value -- two different failures, which is why both assertions are needed.
    one = copy.deepcopy(a)
    one["config"]["identity"]["visible"] = True
    with pytest.raises(AssertionError, match="identity"):
        check_one_variable(one, b, SEEDS[0])


def test_the_stage_report_renormalises_every_accumulating_column(monkeypatch) -> None:
    """``per_1k`` is a rate, and the columns that are not rates are named.

    For a long time only ``birth/1k`` was normalized. Everything else --
    ``grazes`` most importantly, because the milestone's causal claim leaned on it --
    was a per-episode mean compared across arms whose episode length (200 against 183)
    and live agent-step totals differ, so the same behaviour read differently on the arm
    whose population survived longer.

    The graze claim survives renormalisation, which is why relabelling was the fix
    rather than a retraction: 9.07 against 1.65 per 1,000 live agent-steps on Stage A
    seed 0. That number is regenerated here rather than quoted from the report's output.
    """
    from scripts import m9_stage_report
    from scripts.m9_stage_report import birth_rate, live_agent_steps, per_1k, summary

    # The report reaches its runs through a module constant, so the fixture root is
    # substituted there rather than the script learning about fixtures -- it is a tool
    # that operates on real runs and stays so. This test needs only Stage A seed 0,
    # which is committed; the tests needing the whole arm x seed grid carry the ``arms``
    # marker instead. Found by running the clone, not by reading: the literal path was
    # never in this file.
    monkeypatch.setattr(m9_stage_report, "RUNS", fixtures.ARMS_ROOT)
    run = summary("m9_stage_a", 0)
    trained, control = run["final_eval"], run["baseline_uniform_random"]
    assert per_1k(trained["grazes"], trained) == pytest.approx(9.07, abs=0.01)
    assert per_1k(control["grazes"], control) == pytest.approx(1.65, abs=0.01)
    # The two phases differ in BOTH the numerator and the denominator, which is the
    # whole reason a per-episode mean was the wrong comparison.
    assert trained["episode_length"] != control["episode_length"]
    assert live_agent_steps(trained) != live_agent_steps(control)

    # A per-team rate uses that team's own steps, and the team's steps are a strict
    # subset of the arena's, so the two cannot be silently interchanged.
    total = live_agent_steps(trained)
    assert live_agent_steps(trained, PREY) < total
    assert live_agent_steps(trained, PREDATOR) + live_agent_steps(
        trained, PREY
    ) == pytest.approx(total)
    assert per_1k(trained["prey_starvations"], trained, PREY) > per_1k(
        trained["prey_starvations"], trained
    )
    # And the births column is untouched by the renormalisation, so the milestone's
    # published headline is the same number it always was.
    assert birth_rate(trained) == pytest.approx(0.378, abs=0.001)
    assert birth_rate(control) == pytest.approx(0.227, abs=0.001)
    # An empty denominator is nan, never zero: "nobody was alive to contribute" and "a
    # rate of nothing" are different readings.
    assert np.isnan(
        per_1k(
            1.0,
            {
                "episodes": 1.0,
                "prey_live_agent_steps": 0,
                "predator_live_agent_steps": 0,
            },
        )
    )


def _pregnancy_arm_run(tmp_path: Path, arm: ReproductionConfig) -> Path:
    """Write a run directory whose summary.json records ``arm``, and return it.

    No checkpoint: every resolver ``build_env`` calls reads ``summary.json`` alone, and
    the tests below measure the arena rather than a policy. All six blocks it resolves
    are written here, and the hazard is the four that DEFAULT rather than the two that
    refuse: only ``env`` and ``metabolism`` raise on an absent block, while ``traits``,
    ``carcass``, ``identity`` and ``reproduction`` silently return their dataclass
    defaults. A resolver that raises would kill this test loudly and visibly; one that
    defaults leaves it green while measuring an arena nobody chose, which is the
    Milestone 7 defect's precondition exactly. ``ppo`` refuses an absent block as well
    but is not one of the six, because ``build_env`` never calls it. Measured over all
    six.
    """
    run = tmp_path / "m9_control_arm" / "seed0"
    run.mkdir(parents=True)
    summary = {
        "config": {
            "env": {
                "num_predators": 4,
                "num_prey": 8,
                "num_obstacles": 6,
                "num_food": 14,
                "max_cycles": 200,
                "arena_size": 80.0,
            },
            "ppo": {},
            "metabolism": {
                entry.name: getattr(MetabolismConfig(), entry.name)
                for entry in fields(MetabolismConfig)
            },
            "traits": {
                entry.name: getattr(TraitConfig(), entry.name)
                for entry in fields(TraitConfig)
            },
            "carcass": {
                entry.name: getattr(CarcassConfig(), entry.name)
                for entry in fields(CarcassConfig)
            },
            "identity": {"visible": False},
            "reproduction": {
                entry.name: getattr(arm, entry.name) for entry in fields(arm)
            },
        }
    }
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run


@pytest.mark.arms
@pytest.mark.skipif(not fixtures.grid_is_present(), reason=fixtures.skip_reason())
def test_the_pregnancy_control_moves_the_speed_penalty_and_nothing_else(
    tmp_path: Path,
) -> None:
    """The override reaches the ARENA, and both blocks are checked against absolutes.

    This is the Milestone 7 failure shape exactly, and ``build_env``'s own docstring
    records it: swapping one resolver for a default left 307 tests green while every arm
    was replayed under the wrong reward rule and the report exited 0 with both clauses
    of its discriminator firing. A test that only compared the control's block with the
    measurement's would pass if **both** were 1.0, or if both were the dataclass
    defaults, so every reading here is against a literal.

    The fixture arm carries ``pregnant_speed_scale = 0.55``, which is neither the
    dataclass default nor the committed arms' value, so a hand-built
    ``ReproductionConfig`` substituted for the resolved one reads 0.7 here and fails.

    Three depths are asserted, not one: the resolved block, the block the arena's
    ``WorldState`` was handed at ``reset``, and the multiplier ``_pregnancy_authority``
    actually applies to a carrying female's thrust and speed cap. The last is the one
    that decides whether the condition happened at all.
    """
    from scripts import m9_pregnancy_predation as instrument

    arm = _arm(pregnant_speed_scale=0.55, offspring_credit=True, gestation_steps=17)
    run = str(_pregnancy_arm_run(tmp_path, arm))

    measured = instrument.build_condition_env(run)
    control = instrument.build_condition_env(run, instrument.CONTROL_SPEED_SCALE)
    # Absolutes on both sides. 0.55 is the arm's own value and 1.0 is the control's.
    assert measured.reproduction.pregnant_speed_scale == 0.55
    assert control.reproduction.pregnant_speed_scale == 1.0
    # And exactly one field separates them, so the control is one variable and not two.
    differing = [
        entry.name
        for entry in fields(ReproductionConfig)
        if getattr(measured.reproduction, entry.name)
        != getattr(control.reproduction, entry.name)
    ]
    assert differing == ["pregnant_speed_scale"]
    # The roster is the treatment's in both, which is what makes writing the block onto
    # a constructed env equivalent to passing it to the constructor.
    assert measured.possible_agents == control.possible_agents
    assert len(measured.possible_agents) == 24

    for environment, expected in ((measured, 0.55), (control, 1.0)):
        environment.reset(seed=SEED)
        world = environment.world
        # The block the ARENA holds, not the one the attribute holds.
        assert world.reproduction.pregnant_speed_scale == expected
        assert world.reproduction == environment.reproduction
        rows = world.team_rows(PREY)
        females = rows[world.sex[rows] == SEX_FEMALE]
        assert females.size, "the fixture arm has to draw at least one female"
        world.pregnant[females[0]] = True
        authority = environment._pregnancy_authority()
        assert float(authority[females[0]]) == pytest.approx(expected)
        # Nobody else is scaled, at either setting.
        assert float(authority[rows[rows != females[0]]].min()) == 1.0
        environment.close()

    # The committed arms, which is what the measurement itself replays: 0.7 as trained,
    # 1.0 under the control, read out of their own summary.json.
    for name in ("m9_stage_a", "m9_stage_b"):
        for seed in (0, 1, 2):
            arm_run = f"runs/{name}/seed{seed}"
            resolved = instrument.condition_reproduction(arm_run)
            assert resolved.pregnant_speed_scale == 0.7
            overridden = instrument.condition_reproduction(
                arm_run, instrument.CONTROL_SPEED_SCALE
            )
            assert overridden.pregnant_speed_scale == 1.0

    # A control that changes nothing is refused rather than reported as a second
    # measurement: an arm already at 1.0 has no control available. The message this
    # matches on states what each branch expected and what it got, so the empty list
    # appears as "changed []".
    flat = _pregnancy_arm_run(tmp_path / "flat", _arm(pregnant_speed_scale=1.0))
    with pytest.raises(AssertionError, match=r"changed \[\]"):
        instrument.condition_reproduction(str(flat), instrument.CONTROL_SPEED_SCALE)

    # NOTE: this used to end by asserting
    # ``condition_reproduction(run) == condition_reproduction(run, None) ==
    # measured.reproduction``, which turned out to be the SAME CALL three
    # times -- the argument defaults to ``None`` and ``build_condition_env`` writes that
    # very block onto the env. A resolver returning a wrong block returns the same wrong
    # block through all three, so it asserted nothing. It is deleted rather than
    # weakened, and ``test_the_measured_condition_surfaces_whatever_the_resolver
    # _returns`` below is the version with a reachable failing input.


class _ScriptedWorld:
    """Prey rows with pregnancy flags a step is allowed to rewrite, and a sex each.

    ``sex`` defaults to all female, which is the population the instrument measures;
    the tests below pass a male row to check he is excluded from both
    denominators.
    """

    def __init__(self, pregnant: list[bool], sex: list[float] | None = None) -> None:
        count = len(pregnant)
        self.agent_ids = [f"prey_{index}" for index in range(count)]
        self.sex = np.array(
            [SEX_FEMALE] * count if sex is None else sex, dtype=np.float32
        )
        self.pregnant = np.array(pregnant, dtype=bool)

    def team_rows(self, team: str) -> np.ndarray:
        """Every row, always alive. Only the Prey team is ever asked for."""
        assert team == PREY, team
        return np.arange(len(self.agent_ids), dtype=np.int64)


class _ScriptedEnv:
    """One episode, one step, and the pregnancy flags flip inside that step.

    The flip is what makes the read order observable, and a real arena does both halves
    of it: ``_resolve_births`` clears ``pregnant`` on a mother who delivers and
    ``_resolve_matings`` sets it on a female who conceives. Either can land in the same
    step as the strike that kills her, and the state she was in **while the strike was
    resolved** is the one before the step.
    """

    def __init__(
        self,
        before: list[bool],
        after: list[bool],
        sex: list[float] | None = None,
        infos: list[dict] | None = None,
    ) -> None:
        self._before, self._after, self._sex = before, after, sex
        # Per row, the ``infos`` entry the step returns. The default is the whole roster
        # taken by a Predator; the starvation test supplies a starvation instead. Both
        # flags are present because ``ApexMatrixEnv`` splits the death cause at the
        # source and an instrument that read the wrong one would report starvation as
        # predation.
        self._infos = infos
        # Every seed ``reset`` was called with, in order, so the replay's own choice of
        # layout band can be asserted rather than inferred from arithmetic about it.
        self.seeds: list[int | None] = []
        self.world = _ScriptedWorld(before, sex)
        self.agents = list(self.world.agent_ids)

    def reset(self, seed: int | None = None):
        """Rebuild the world at the pre-step flags and bring the roster up."""
        self.seeds.append(seed)
        self.world = _ScriptedWorld(self._before, self._sex)
        self.agents = list(self.world.agent_ids)
        return {agent: np.zeros(1, dtype=np.float32) for agent in self.agents}, {}

    def step(self, actions):
        """Rewrite the flags, then report each row's death notice."""
        del actions
        self.world.pregnant[:] = np.array(self._after, dtype=bool)
        self.agents = []
        default = {"captured": True, "starved": False}
        infos = {
            agent: dict(default if self._infos is None else self._infos[index])
            for index, agent in enumerate(self.world.agent_ids)
        }
        return {}, {}, {}, {}, infos

    def close(self) -> None:
        """Nothing to release."""


class _RestingPolicy:
    """Returns a zero action for every observation handed to it."""

    def act_from_observations(self, observations, deterministic: bool = True):
        """One zeroed four-channel action per agent."""
        del deterministic
        return {agent: np.zeros(4, dtype=np.float32) for agent in observations}


def test_the_pregnancy_flag_is_read_before_the_step_and_not_after() -> None:
    """Moving the read after ``env.step`` has to change the tally, and it does.

    The instrument's whole claim about *which* female was eaten rests on one ordering,
    and on the committed arms a real replay **provably cannot distinguish the death
    attribution**: measured both ways it gives the identical death counts, and the
    denominators move by about 0.01%. A flag that changes inside the step is that rare,
    so a replay is the wrong instrument for pinning the ordering. These
    two scenarios are the two ways the arena itself rewrites the flag mid-step, and each
    is arranged so the aggregate counts **differ** rather than merely permute: a
    symmetric flip would leave both totals unchanged and prove nothing.

    Scenario one is a mother who delivers in the step she is taken. Read before, she is
    one pregnant death over one pregnant step; read after, she is a second non-pregnant
    death and the pregnant denominator is empty. Scenario two is the mirror image, two
    females who conceive in the step they are taken: read before there is no pregnant
    death at all, read after there are two.
    """
    from scripts import m9_pregnancy_predation as instrument

    delivered = instrument.replay(
        _ScriptedEnv([True, False], [False, False]),
        {PREY: _RestingPolicy()},
        episodes=1,
    )
    assert delivered == {
        "pregnant_deaths": 1,
        "pregnant_steps": 1,
        "other_deaths": 1,
        "other_steps": 1,
    }

    conceived = instrument.replay(
        _ScriptedEnv([False, False], [True, True]),
        {PREY: _RestingPolicy()},
        episodes=1,
    )
    assert conceived == {
        "pregnant_deaths": 0,
        "pregnant_steps": 0,
        "other_deaths": 2,
        "other_steps": 2,
    }


def test_the_pregnancy_ratio_is_nan_wherever_it_is_undefined() -> None:
    """Three undefined cases, and none of them is 0.0 or a ``ZeroDivisionError``.

    "No pregnant female was ever alive", "none was ever eaten" and "no non-pregnant
    female was ever eaten" are three different readings, and a table printing 0.00 for
    any of them asserts something the measurement did not observe. The interval and the
    settling figure inherit the same rule.

    The pre-registered arithmetic is checked here too, because every reported figure
    follows from it: at 50 pregnant and 890 non-pregnant deaths the log-ratio
    standard error is 0.145 and the interval is about x/÷1.33.
    """
    from scripts import m9_pregnancy_predation as instrument

    assert np.isnan(instrument.rate(0, 0))
    assert instrument.rate(0, 1) == 0.0
    assert instrument.rate(2, 1000) == pytest.approx(2.0)

    # An empty pregnant denominator, an empty non-pregnant denominator, and a
    # non-pregnant denominator with no deaths in it -- the division that would raise.
    undefined = (
        {
            "pregnant_deaths": 0,
            "pregnant_steps": 0,
            "other_deaths": 5,
            "other_steps": 90,
        },
        {
            "pregnant_deaths": 1,
            "pregnant_steps": 10,
            "other_deaths": 5,
            "other_steps": 0,
        },
        {
            "pregnant_deaths": 1,
            "pregnant_steps": 10,
            "other_deaths": 0,
            "other_steps": 90,
        },
    )
    for tally in undefined:
        assert np.isnan(instrument.ratio(tally)), tally
        assert all(np.isnan(bound) for bound in instrument.log_ratio_interval(tally))
        assert np.isnan(instrument.settling_episodes(tally, 1000)), tally

    doubled = {
        "pregnant_deaths": 50,
        "pregnant_steps": 25_000,
        "other_deaths": 890,
        "other_steps": 890_000,
    }
    assert instrument.ratio(doubled) == pytest.approx(2.0)
    low, high = instrument.log_ratio_interval(doubled)
    # Multiplicative rather than symmetric: the two bounds are the centre times and
    # divided by the same factor, which is the pre-registered x/÷1.33.
    assert high / 2.0 == pytest.approx(1.33, abs=0.005)
    assert low * high == pytest.approx(4.0)
    assert low > 1.0
    # An effect this size is already settled at the N that measured it.
    assert instrument.settling_episodes(doubled, 1000) < 1000

    # A ratio of 1.1 on the same event counts does not clear 1, and the honest
    # deliverable is the N that would -- reported, never acted on.
    marginal = dict(doubled, other_steps=489_500)
    assert instrument.ratio(marginal) == pytest.approx(1.1)
    low, high = instrument.log_ratio_interval(marginal)
    assert low < 1.0 < high
    assert instrument.settling_episodes(marginal, 1000) > 1000

    # And a ratio of exactly 1 is settled by no finite N.
    flat = dict(doubled, other_steps=445_000)
    assert instrument.ratio(flat) == pytest.approx(1.0)
    assert np.isnan(instrument.settling_episodes(flat, 1000))


@pytest.mark.arms
@pytest.mark.skipif(not fixtures.grid_is_present(), reason=fixtures.skip_reason())
def test_the_pregnancy_band_is_held_out_from_every_training_band() -> None:
    """The 1,000 layouts are disjoint from all three arms' training layouts.

    Premise rather than trust. The extension runs upward inside the band the arms were
    already evaluated on, and the training bands are read out of each arm's own
    ``summary.json`` -- ``iterations x episodes_per_iteration`` -- rather than from
    arithmetic about them.
    """
    from scripts import m9_pregnancy_predation as instrument
    from src.algorithms.mappo import EVAL_SEED_BAND, TRAIN_SEED_BAND

    assert instrument.EVAL_SEED_BAND == EVAL_SEED_BAND
    band = range(
        instrument.EVAL_SEED_BAND,
        instrument.EVAL_SEED_BAND + instrument.MEASUREMENT_EPISODES,
    )
    assert len(band) == 1_000

    highest = 0
    for arm in instrument.ARMS:
        for seed in instrument.SEEDS:
            run = Path(f"runs/{arm}/seed{seed}")
            recorded = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            training = recorded["config"]["training"]
            assert training["seed"] == seed
            episodes = training["iterations"] * training["episodes_per_iteration"]
            assert episodes == 400
            start = TRAIN_SEED_BAND * (seed + 1)
            trained = range(start, start + episodes)
            assert not set(band) & set(trained), (arm, seed)
            highest = max(highest, trained[-1])
    # Six hundred thousand seeds of margin, and it grows rather than shrinks with N.
    assert min(band) - highest > 500_000


def test_the_tallies_file_refuses_a_mixed_torch_thread_count(tmp_path: Path) -> None:
    """Twelve conditions measured at two thread counts are not one measurement.

    A guard rather than a note, because this project has already been bitten by exactly
    this: a 1-ulp difference in a beam direction amplified into categorical
    disagreement on ~49% of comparisons, and the replay samples actions with
    ``deterministic=False``, so a 1-ulp shift in a logit can flip a drawn action. The
    twelve arm-conditions run in one process, which makes the count uniform by
    construction -- and a property that holds by construction is exactly the kind this
    project has twice found silently broken, so it is asserted on the way out.

    Both directions are checked. A uniform layout writes a file whose every printed
    figure is re-derivable from the four counts by arithmetic; a mixed one
    raises instead of averaging over the difference or recording only one of the two.
    """
    from scripts import m9_pregnancy_predation as instrument

    counts = {
        "pregnant_deaths": 42,
        "pregnant_steps": 25_237,
        "other_deaths": 886,
        "other_steps": 614_442,
    }
    keys = [
        (name, run) for name, _ in instrument.CONDITIONS for run in instrument._runs()
    ]
    results = {key: dict(counts) for key in keys}
    blocks = {key: ReproductionConfig() for key in keys}
    layout = {
        key: {
            "torch_num_threads": 8,
            "started_utc": "2026-08-13T18:00:00Z",
            "finished_utc": "2026-08-13T18:05:00Z",
            "seconds": 300.0,
        }
        for key in keys
    }

    path = tmp_path / "tallies.json"
    instrument._write_tallies(path, 1000, results, blocks, layout)
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["torch_num_threads"] == 8
    assert written["all_conditions_in_one_process"] is True
    assert written["episodes_per_arm_condition"] == 1000
    assert written["layout_seeds"] == [900_000, 900_999]
    # The printed rate and ratio follow from the stored counts and nothing else.
    stored = written["conditions"][0]["arms"][0]
    assert stored["torch_num_threads"] == 8
    assert instrument.rate(
        stored["pregnant_deaths"], stored["pregnant_steps"]
    ) == pytest.approx(1.66, abs=0.005)
    assert instrument.ratio(stored) == pytest.approx(1.15, abs=0.005)

    # One condition measured at a different thread count, which is the case that has to
    # be made loud rather than recorded quietly.
    mixed = dict(layout)
    mixed[keys[-1]] = dict(layout[keys[-1]], torch_num_threads=4)
    with pytest.raises(AssertionError, match=r"\[4, 8\]"):
        instrument._write_tallies(path, 1000, results, blocks, mixed)


# --- The fence that was missing under the pregnancy instrument ---------------
#
# Every assertion below covers a sabotage that left 396 tests green. The two worth
# naming: ``CONDITIONS`` flipped to two ``None`` entries makes the control a
# second copy of the measurement, which is ``carcass=None`` from Milestone 7 verbatim,
# and counting a starved female as predation would swamp the signal, because
# prey starvations run 2.47-4.93 per episode and are the dominant death cause on these
# arms.


def test_the_two_pregnancy_conditions_are_not_the_same_condition(
    tmp_path: Path, monkeypatch
) -> None:
    """Exactly one condition resolves the arm and exactly one overrides it.

    The collapsed form -- two ``None`` entries -- is the shape that makes the whole
    49-minute run vacuous while exiting 0: both tables print, all 48 counts are real
    measurements, and the ratio of ratios is a number divided by itself. Nothing in the
    output says so, because nothing in the output could.

    ``main`` refuses it before measuring anything, and that refusal is exercised here
    rather than described: with the collapsed tuple in place the call raises instead of
    spending an hour producing a table nobody can read as a control.
    """
    from scripts import m9_pregnancy_predation as instrument

    overrides = [override for _, override in instrument.CONDITIONS]
    assert len(instrument.CONDITIONS) == 2, instrument.CONDITIONS
    assert overrides.count(None) == 1, instrument.CONDITIONS
    assert [isinstance(o, float) for o in overrides].count(True) == 1, overrides
    assert len({name for name, _ in instrument.CONDITIONS}) == 2
    assert instrument.CONTROL_SPEED_SCALE == 1.0

    # Four rejected shapes, and each is a different way the run goes vacuous. The guard
    # is one assertion on the triple ``(entries, resolving, overriding)`` -- two earlier
    # guards whose messages were indistinguishable were folded into it -- so each case
    # is matched on the triple it reports rather than on shared wording.
    rejected = {
        # Both conditions resolve the arm: the collapsed form, and the one that makes
        # the contrast a number divided by itself.
        "collapsed": ((("measured", None), ("control", None)), "2 entries with 2"),
        # Neither resolves it: there is no measurement of the shipped world at all.
        "no_measured": (
            (("a", 0.7), ("control", 1.0)),
            "2 entries with 0",
        ),
        # An override that is not a float. One None, two entries -- the count-of-None
        # check alone passes this cleanly.
        "int_override": ((("measured", None), ("control", 1)), "with 1 resolving"),
        # Three conditions carrying one float: the case the folded-away first guard was
        # the only one to catch, and which nothing drove before this.
        "three": (
            (("measured", None), ("control", 1.0), ("extra", None)),
            "3 entries",
        ),
    }
    for label, (conditions, message) in rejected.items():
        monkeypatch.setattr(instrument, "CONDITIONS", conditions)
        with pytest.raises(AssertionError, match=message):
            instrument.main(
                ["--episodes", "1", "--tallies", str(tmp_path / f"{label}.json")]
            )


def test_the_arena_the_measurement_builds_carries_the_conditions_penalty(
    monkeypatch,
) -> None:
    """The env ``measure`` actually replayed, not the one a test built itself.

    ``test_the_pregnancy_control_moves_the_speed_penalty_and_nothing_else`` asserts the
    arena :func:`build_condition_env` returns. That is one call short of the claim: the
    measurement calls ``measure``, and whether *that* path carries the override to the
    arena was unasserted. A spy on ``replay`` reads the block off the env after the
    episode has run, so this is the arena the counts came out of.

    One episode per condition, through the real arms, because the point is the wiring.
    """
    from scripts import m9_pregnancy_predation as instrument

    seen: dict[str, float] = {}
    real_replay = instrument.replay

    def spy(env, policies, episodes):
        tally = real_replay(env, policies, episodes)
        # After the episode: the attribute AND the block the arena's own WorldState was
        # handed at reset, which is the one ``_pregnancy_authority`` reads every step.
        seen["attribute"] = env.reproduction.pregnant_speed_scale
        seen["arena"] = env.world.reproduction.pregnant_speed_scale
        seen["episodes"] = episodes
        return tally

    monkeypatch.setattr(instrument, "replay", spy)
    monkeypatch.setattr(instrument, "EPISODES", 1)

    instrument.measure(fixtures.arm("m9_stage_a"), pregnant_speed_scale=1.0)
    assert seen == {"attribute": 1.0, "arena": 1.0, "episodes": 1}

    seen.clear()
    instrument.measure(fixtures.arm("m9_stage_a"))
    assert seen == {"attribute": 0.7, "arena": 0.7, "episodes": 1}


def test_a_male_prey_enters_neither_pregnancy_denominator() -> None:
    """Only females gestate, so only females may be counted, alive or eaten.

    A male row carries ``pregnant`` False in the shipped arena, so dropping the sex
    filter would move male steps into the *non-pregnant* denominator and inflate it --
    diluting the ratio toward 1 rather than breaking anything visibly. The male here is
    given ``pregnant = True``, which the arena never produces, precisely so the failure
    is loud instead: without the filter he lands in the pregnant numerator.
    """
    from scripts import m9_pregnancy_predation as instrument

    tally = instrument.replay(
        _ScriptedEnv([False, True], [False, True], sex=[SEX_FEMALE, SEX_MALE]),
        {PREY: _RestingPolicy()},
        episodes=1,
    )
    assert tally == {
        "pregnant_deaths": 0,
        "pregnant_steps": 0,
        "other_deaths": 1,
        "other_steps": 1,
    }


def test_a_starved_female_contributes_a_step_and_not_a_predation_death() -> None:
    """The measurement is predation, and starvation is the dominant death cause.

    ``ApexMatrixEnv`` splits the cause at the source -- ``infos`` carries ``starved``
    and ``captured`` as separate flags -- for exactly the reason this test exists: prey
    starvations run 2.47-4.93 per episode on these arms, so an instrument that counted
    any death would be reporting mostly starvation and calling it predation. She still
    contributes her live agent-step, because she was alive and exposed during it.
    """
    from scripts import m9_pregnancy_predation as instrument

    tally = instrument.replay(
        _ScriptedEnv(
            [True, False],
            [True, False],
            infos=[
                {"captured": False, "starved": True},
                {"captured": True, "starved": False},
            ],
        ),
        {PREY: _RestingPolicy()},
        episodes=1,
    )
    assert tally == {
        "pregnant_deaths": 0,
        "pregnant_steps": 1,
        "other_deaths": 1,
        "other_steps": 1,
    }


def test_the_replay_resets_on_exactly_the_held_out_band() -> None:
    """The held-out band pinned to the replay rather than to arithmetic about it.

    ``test_the_pregnancy_band_is_held_out_from_every_training_band`` proves the band is
    disjoint from training. It does not prove the replay *uses* that band -- the seeds
    the instrument hands ``reset`` were unasserted, so a stride, an offset or the
    training band itself would have gone unnoticed.
    """
    from scripts import m9_pregnancy_predation as instrument

    env = _ScriptedEnv([False], [False])
    instrument.replay(env, {PREY: _RestingPolicy()}, episodes=5)
    assert env.seeds == list(
        range(instrument.EVAL_SEED_BAND, instrument.EVAL_SEED_BAND + 5)
    )
    assert env.seeds == [900_000, 900_001, 900_002, 900_003, 900_004]


def test_the_pregnancy_pooling_and_settling_arithmetic_is_exact() -> None:
    """Pooling by addition, and the settling figure at its own boundary.

    ``_pooled`` is checked on two **unequal** tallies against a hand sum, because equal
    ones cannot tell addition from averaging or from taking the first.

    ``settling_episodes`` is checked against a closed form with no free parameter rather
    than against an inequality. The Katz interval touches 1 exactly when
    ``|log ratio| == 1.96 * se``, and at that point the required N **is** the N that
    measured it. So a tally built to sit on that boundary must return its own episode
    count, and the check is an identity rather than a re-implementation of the formula.
    """
    import math

    from scripts import m9_pregnancy_predation as instrument

    left = {
        "pregnant_deaths": 3,
        "pregnant_steps": 11,
        "other_deaths": 5,
        "other_steps": 17,
    }
    right = {
        "pregnant_deaths": 40,
        "pregnant_steps": 500,
        "other_deaths": 600,
        "other_steps": 7_000,
    }
    assert instrument._pooled([left, right]) == {
        "pregnant_deaths": 43,
        "pregnant_steps": 511,
        "other_deaths": 605,
        "other_steps": 7_017,
    }
    # Order cannot matter, and one tally alone is itself.
    assert instrument._pooled([right, left]) == instrument._pooled([left, right])
    assert instrument._pooled([left]) == left

    # 100 deaths on each side gives se = sqrt(1/100 + 1/100) exactly. Place the ratio at
    # exp(1.96 * se) and the interval's lower bound sits on 1, so the N that settles the
    # effect is the N in hand.
    standard_error = math.sqrt(1.0 / 100 + 1.0 / 100)
    boundary = math.exp(1.96 * standard_error)
    steps = 1_000_000
    tally = {
        "pregnant_deaths": 100,
        "pregnant_steps": steps,
        "other_deaths": 100,
        "other_steps": round(steps * boundary),
    }
    assert instrument.ratio(tally) == pytest.approx(boundary, rel=1e-6)
    low, _ = instrument.log_ratio_interval(tally)
    assert low == pytest.approx(1.0, abs=1e-5)
    assert instrument.settling_episodes(tally, 1000) == pytest.approx(1000.0, abs=0.01)
    assert instrument.settling_episodes(tally, 250) == pytest.approx(250.0, abs=0.01)


def test_the_pregnancy_contrast_carries_its_own_interval_and_counts() -> None:
    """The ratio of ratios, which is the only quantity about the CAUSE.

    Two ratios and a difference are three numbers. The delivered report stated the first
    two and then named a cause, which is naming a cause no contrast was ever computed
    for -- and M9 already shipped one of those. The standard error is the four death
    counts in quadrature, so the same rule binds this ratio too: no interval without the
    events under it.
    """
    import math

    from scripts import m9_pregnancy_predation as instrument

    # The delivered measurement, and the interval that does not exclude no difference.
    measured = {
        "pregnant_deaths": 233,
        "pregnant_steps": 144_609,
        "other_deaths": 4_610,
        "other_steps": 3_706_316,
    }
    control = {
        "pregnant_deaths": 199,
        "pregnant_steps": 143_145,
        "other_deaths": 4_675,
        "other_steps": 3_714_066,
    }
    centre, low, high = instrument.contrast(measured, control)
    assert centre == pytest.approx(1.173, abs=0.001)
    assert low == pytest.approx(0.967, abs=0.001)
    assert high == pytest.approx(1.423, abs=0.001)
    assert low < 1.0 < high, "the delivered contrast does not exclude no difference"

    # The standard error is all four counts, not two: dropping either condition's pair
    # would narrow the interval and manufacture a difference.
    spread = math.exp(1.96 * math.sqrt(1 / 233 + 1 / 4610 + 1 / 199 + 1 / 4675))
    assert high / centre == pytest.approx(spread, rel=1e-9)
    assert centre / low == pytest.approx(spread, rel=1e-9)

    # Identical conditions are exactly 1 and cannot be reported as a difference.
    same = instrument.contrast(measured, measured)
    assert same[0] == pytest.approx(1.0)
    assert same[1] < 1.0 < same[2]

    # Undefined wherever any of the four death counts is empty.
    for empty in ("pregnant_deaths", "other_deaths"):
        broken = dict(control, **{empty: 0})
        assert all(np.isnan(value) for value in instrument.contrast(measured, broken))
        assert all(np.isnan(value) for value in instrument.contrast(broken, measured))


@pytest.mark.arms
@pytest.mark.skipif(not fixtures.grid_is_present(), reason=fixtures.skip_reason())
def test_the_report_counts_directions_and_captures_its_own_thread_count(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Direction count, stage rows, and the capture SITE in one real ``main``.

    The direction count is driven by a hand-built six-arm set whose answer is **4 of 6**
    and not 6, so a counter that reported the number of arms, or the number above zero,
    fails. Stage A is built to clear 1 and Stage B to sit exactly on it, which is the
    shape that has to be visible: pooling is by addition of counts, and a grouping that
    does not clear 1 is printed beside the one that does.

    The thread count and both timestamps are asserted at the **capture site**, because
    the uniformity assertion previously only ever saw values a test supplied
    itself; here ``torch.get_num_threads`` returns a sentinel no code path can guess and
    the sentinel has to appear in the file, which is what proves the writer records what
    the process was actually running under.
    """
    from datetime import datetime

    from scripts import m9_pregnancy_predation as instrument

    # ratio = (pd / 10_000) / (od / 100_000) = 10 * pd / od.
    high = {
        "pregnant_deaths": 20,
        "pregnant_steps": 10_000,
        "other_deaths": 100,
        "other_steps": 100_000,
    }
    low = {
        "pregnant_deaths": 5,
        "pregnant_steps": 10_000,
        "other_deaths": 100,
        "other_steps": 100_000,
    }
    flat = {
        "pregnant_deaths": 10,
        "pregnant_steps": 10_000,
        "other_deaths": 100,
        "other_steps": 100_000,
    }
    assert instrument.ratio(high) == pytest.approx(2.0)
    assert instrument.ratio(low) == pytest.approx(0.5)
    assert instrument.ratio(flat) == pytest.approx(1.0)
    # Stage A is three highs; Stage B is one high and two lows, pooling to exactly 1.
    plan = [high, high, high, high, low, low]

    def fake_measure(run, episodes=None, pregnant_speed_scale=None):
        assert episodes == 1, episodes
        if pregnant_speed_scale is None:
            return dict(plan[instrument._runs().index(run)])
        return dict(flat)

    monkeypatch.setattr(instrument, "measure", fake_measure)
    monkeypatch.setattr(instrument.torch, "get_num_threads", lambda: 3)

    path = tmp_path / "hand_built.json"
    assert instrument.main(["--episodes", "1", "--tallies", str(path)]) == 0
    printed = capsys.readouterr().out

    assert "above 1 on 4 of 6 arms" in printed, printed
    assert "above 1 on 0 of 6 arms" in printed, printed
    # Three groupings, each in three rows -- both conditions and the contrast --
    # and no ratio without the events under it. The grouping label of a stage
    # row carries no seed, which is what separates these nine from the six per-seed
    # contrast rows below them.
    stage_rows = [
        line
        for line in printed.splitlines()
        if line.startswith(("m9_stage", "all six"))
        and "/" not in line.split()[0]
        and ("yes" in line or "NO" in line)
    ]
    assert len(stage_rows) == 9, stage_rows
    labels = [tuple(line.split()[:2]) for line in stage_rows]
    assert labels == [
        ("m9_stage_a", "measured"),
        ("m9_stage_a", "control"),
        ("m9_stage_a", "contrast"),
        ("m9_stage_b", "measured"),
        ("m9_stage_b", "control"),
        ("m9_stage_b", "contrast"),
        ("all", "six"),
        ("all", "six"),
        ("all", "six"),
    ], labels
    # Stage A's measured row clears 1 on this hand-built set and Stage B's does not,
    # which is the shape that has to be visible.
    assert stage_rows[0].endswith("yes"), stage_rows[0]
    assert stage_rows[3].endswith("NO"), stage_rows[3]
    # Every stage row carries its event counts, and the contrast rows carry BOTH
    # conditions' -- the standard error is built from all four, so a contrast printed
    # over two of them is showing half its own denominator.
    for line in stage_rows:
        preg, other = line.split()[-3:-1]
        if " contrast " in line:
            assert "/" in preg and "/" in other, line
            for pair in (preg, other):
                left, right = pair.split("/")
                assert left.isdigit() and right.isdigit(), line
                assert int(left) > 0 and int(right) > 0, line
        else:
            assert preg.isdigit() and other.isdigit(), line
            assert int(preg) > 0 and int(other) > 0, line
    # Stage A: 60 pregnant deaths measured against 30 control, 300 non-pregnant each.
    assert "60/30" in stage_rows[2] and "300/300" in stage_rows[2], stage_rows[2]
    # All six: 90 measured against 60 control, 600 non-pregnant each.
    assert "90/60" in stage_rows[8] and "600/600" in stage_rows[8], stage_rows[8]
    assert "1.500 [" in printed, printed
    # The contrast's settling figure comes out of committed code, not a document.
    assert "a contrast of this size clears 1 at" in printed, printed
    assert "REPORTED, NOT ACTED ON" in printed, printed
    assert "RATIO OF RATIOS" in printed

    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["torch_num_threads"] == 3
    assert "torch_num_threads_source" not in json.dumps(written)
    for condition in written["conditions"]:
        for arm in condition["arms"]:
            assert arm["torch_num_threads"] == 3, arm["run"]
            started = datetime.strptime(arm["started_utc"], "%Y-%m-%dT%H:%M:%SZ")
            finished = datetime.strptime(arm["finished_utc"], "%Y-%m-%dT%H:%M:%SZ")
            assert finished >= started
            assert arm["seconds"] >= 0.0


@pytest.mark.arms
@pytest.mark.skipif(not fixtures.grid_is_present(), reason=fixtures.skip_reason())
def test_the_committed_arms_really_carry_the_shipped_speed_penalty() -> None:
    """0.7 read off a run that exists, not defaulted from an absent one.

    ``resolve_reproduction_config`` resolves an **absent** block to
    ``ReproductionConfig()``, whose ``pregnant_speed_scale`` is itself 0.7. So asserting
    0.7 alone passes against a directory that does not exist, which is what the original
    assertion did. Existence is checked first, the block is checked to be in the
    file, and two fields the default does **not** carry sit beside the penalty --
    ``enabled`` and the dormant roster -- so a defaulted block cannot satisfy this.
    """
    from src.envs.observation import ReproductionConfig as Block
    from src.visualization.run_loader import resolve_reproduction_config

    from scripts import m9_pregnancy_predation as instrument

    default = Block()
    assert default.pregnant_speed_scale == 0.7, (
        "the premise of this test: the default carries the same 0.7 the arms do, which "
        "is why existence has to be asserted separately"
    )
    assert not default.enabled and default.extra_prey_slots == 0

    for run in instrument._runs():
        directory = Path(run)
        assert directory.is_dir(), run
        summary = directory / "summary.json"
        assert summary.is_file(), summary
        recorded = json.loads(summary.read_text(encoding="utf-8"))
        block = recorded["config"]["reproduction"]
        assert block, f"{run} records no reproduction block"
        assert block["pregnant_speed_scale"] == 0.7, run
        resolved = resolve_reproduction_config(run)
        assert resolved.pregnant_speed_scale == 0.7, run
        # Fields the absent-block default cannot produce, so this cannot pass on a run
        # that is not there.
        assert resolved.enabled is True, run
        assert resolved.extra_prey_slots == 8, run
        assert resolved.extra_predator_slots == 4, run
        assert resolved != default, run
        assert instrument.condition_reproduction(run) == resolved, run
        overridden = instrument.condition_reproduction(
            run, instrument.CONTROL_SPEED_SCALE
        )
        assert overridden.pregnant_speed_scale == 1.0, run
        assert overridden.enabled is True and overridden.extra_prey_slots == 8, run

    # And the guard is reachable on the measured branch too: a resolver that quietly
    # returned a different block would be caught here.
    # Deliberately absent, and deliberately NOT a fixture path: the point is what an
    # absent run resolves to.
    #
    # What this may be read as claiming is narrow. On an absent **path** four
    # of the five reproduction-adjacent resolvers silently default -- ``identity`` among
    # them, because ``_refuse_a_blind_arm_at_todays_width`` has no loadable checkpoint
    # to object to -- and only ``resolve_metabolism_config`` raises. The asymmetry this
    # project documents between an absent *block* and an incomplete one is real; it is
    # not an asymmetry between resolvers on an absent path. Making this assert a raise
    # rather than a silent default is not reachable without changing ``src/``. The
    # silent default is the documented behaviour and is what this asserts.
    missing = Path("runs/does_not_exist_m9/seed0")
    assert not missing.exists()
    assert resolve_reproduction_config(missing) == default, (
        "an absent run resolves to the default, which is exactly why the assertions "
        "above check existence and the non-default fields"
    )


# --- Three assertions that were left unfenced --------------------------------


def test_the_measured_condition_surfaces_whatever_the_resolver_returns(
    monkeypatch,
) -> None:
    """The ``None`` branch, given a failing input it can actually fail on.

    The assertion inside ``condition_reproduction``'s ``None`` branch is a tautology --
    ``override`` *is* ``resolved`` there, so it compares an object with itself -- and
    the test that stood in for it called the same function three ways and compared
    the results, which a wrong resolver satisfies perfectly. This drives the branch from
    outside instead: the resolver is replaced with one returning a block that is **not**
    the arm's, and the measured condition has to carry that block through to the arena
    rather than quietly substituting the arm's own or a default.

    That is the property the measurement depends on and the only one this branch can be
    held to. The guard that stops the collapsed-conditions failure is ``main``'s
    ``CONDITIONS`` pair, driven by
    ``test_the_two_pregnancy_conditions_are_not_the_same_condition``.
    """
    from scripts import m9_pregnancy_predation as instrument

    forged = ReproductionConfig(
        enabled=True,
        extra_predator_slots=4,
        extra_prey_slots=8,
        pregnant_speed_scale=0.31,
        gestation_steps=13,
    )
    assert forged.pregnant_speed_scale != ReproductionConfig().pregnant_speed_scale
    monkeypatch.setattr(instrument, "resolve_reproduction_config", lambda run: forged)

    # The measured condition is whatever the resolver said, field for field.
    assert instrument.condition_reproduction(fixtures.arm("m9_stage_a")) == forged
    assert (
        instrument.condition_reproduction(
            fixtures.arm("m9_stage_a")
        ).pregnant_speed_scale
        == 0.31
    )
    # And the control moves exactly one field off that same forged block, so a control
    # built from the shipped default rather than from the resolver's output is caught.
    control = instrument.condition_reproduction(
        fixtures.arm("m9_stage_a"), instrument.CONTROL_SPEED_SCALE
    )
    assert control.pregnant_speed_scale == 1.0
    assert control.gestation_steps == 13
    assert control == replace(forged, pregnant_speed_scale=1.0)

    # It reaches the arena the measurement builds, which is where it matters.
    environment = instrument.build_condition_env(fixtures.arm("m9_stage_a"))
    try:
        environment.reset(seed=SEED)
        assert environment.world.reproduction.pregnant_speed_scale == 0.31
    finally:
        environment.close()


def test_the_settling_arithmetic_is_pinned_off_the_boundary(tmp_path: Path) -> None:
    """The exponent, which the boundary fixed point cannot see.

    ``test_the_pregnancy_pooling_and_settling_arithmetic_is_exact`` places the ratio
    exactly where ``z * se / |log ratio| == 1``, and ``1 ** k == 1`` for every ``k`` --
    so dropping the ``** 2`` left 405 tests green while the printed "clears 1 at 259
    episodes" silently became 508.

    The identity here is off that point and is a closed form with no free parameter: at
    ``|log ratio| = 2 * z * se`` the bracket is exactly ``1/2``, so the required N is
    **``episodes / 4``**. An exponent of 1 gives ``episodes / 2``, an exponent of 3
    gives ``episodes / 8``, and only the square passes. The contrast's settling is
    pinned the same way, on four counts instead of two.
    """
    import math

    from scripts import m9_pregnancy_predation as instrument

    standard_error = math.sqrt(1.0 / 100 + 1.0 / 100)
    steps = 1_000_000
    tally = {
        "pregnant_deaths": 100,
        "pregnant_steps": steps,
        "other_deaths": 100,
        "other_steps": round(steps * math.exp(2 * 1.96 * standard_error)),
    }
    # Twice the boundary log ratio, so a quarter of the exposure settles it.
    assert instrument.settling_episodes(tally, 1000) == pytest.approx(250.0, abs=0.05)
    assert instrument.settling_episodes(tally, 4000) == pytest.approx(1000.0, abs=0.2)
    # And half the boundary log ratio needs four times the exposure, which is the same
    # identity read in the other direction.
    quarter = {
        "pregnant_deaths": 100,
        "pregnant_steps": steps,
        "other_deaths": 100,
        "other_steps": round(steps * math.exp(0.5 * 1.96 * standard_error)),
    }
    assert instrument.settling_episodes(quarter, 1000) == pytest.approx(4000.0, abs=2.0)

    # The contrast settling figure, on the same identity over four death counts. Its
    # standard error is sqrt(4/100) = 0.2; place the contrast at twice 1.96 * that.
    contrast_se = math.sqrt(4.0 / 100)
    measured = {
        "pregnant_deaths": 100,
        "pregnant_steps": steps,
        "other_deaths": 100,
        "other_steps": round(steps * math.exp(2 * 1.96 * contrast_se)),
    }
    control = {
        "pregnant_deaths": 100,
        "pregnant_steps": steps,
        "other_deaths": 100,
        "other_steps": steps,
    }
    assert instrument.contrast(measured, control)[0] == pytest.approx(
        math.exp(2 * 1.96 * contrast_se), rel=1e-6
    )
    assert instrument.contrast_settling_episodes(
        measured, control, 1000
    ) == pytest.approx(250.0, abs=0.05)
    assert instrument.contrast_settling_episodes(
        measured, control, 2000
    ) == pytest.approx(500.0, abs=0.1)
    # Undefined where any death count is empty, and where the contrast is exactly 1.
    assert np.isnan(instrument.contrast_settling_episodes(control, control, 1000))
    assert np.isnan(
        instrument.contrast_settling_episodes(
            measured, dict(control, other_deaths=0), 1000
        )
    )

    # And the figure the deliverable quotes is emitted by this code, not derived in a
    # document: the delivered contrast settles at 1,473 episodes per arm-condition
    # (exactly 1472.5). The hand-derived "~1,470" this comment used to carry came from
    # rounding se to 0.0987 and was wrong by 1.4 -- which is why the figure is printed
    # by the instrument now rather than carried in prose.
    delivered_measured = {
        "pregnant_deaths": 233,
        "pregnant_steps": 144_609,
        "other_deaths": 4_610,
        "other_steps": 3_706_316,
    }
    delivered_control = {
        "pregnant_deaths": 199,
        "pregnant_steps": 143_145,
        "other_deaths": 4_675,
        "other_steps": 3_714_066,
    }
    assert instrument.contrast_settling_episodes(
        delivered_measured, delivered_control, 1000
    ) == pytest.approx(1472.5, abs=0.5)
    del tmp_path


def test_the_audit_verdicts_on_the_named_tests() -> None:
    """A mutation is CAUGHT only when a test written for it failed.

    ``apply_and_run`` runs the whole suite without ``-x``, and the moment it did,
    "the suite went red" stopped meaning "this was caught". Any
    unrelated failure, from a dirty baseline or a second defect, converted a survivor
    into a CAUGHT. That happened in practice at roughly 1 case in 38, and the same
    misreading was made by hand for an hour while fixing the change that introduced
    the whole-suite run.

    **INCONCLUSIVE is the point of this test.** It is not a softer CAUGHT: it says the
    audit produced no evidence either way and must be re-run against a clean baseline.
    Folding it into a "0 survived" total is exactly the laundering the verdict rule
    exists to stop, so ``main`` counts it apart and returns non-zero for it.

    This governs every audit in the repository -- M7, M8 and M9 all run through the same
    function -- which is why it is pinned here rather than left to the record.
    """
    from scripts.m7_mutation_audit import _verdict

    # A named test failed: that is the evidence, whatever else the suite did.
    assert _verdict(1, 1) == "CAUGHT"
    assert _verdict(1, 3) == "CAUGHT"
    # Nothing failed at all: the sabotage was invisible to the whole suite.
    assert _verdict(0, 0) == "SURVIVED"
    # Something failed and it was not the assertion under test. NOT caught.
    assert _verdict(1, 0) == "INCONCLUSIVE"
    assert _verdict(5, 0) == "INCONCLUSIVE"
    # A named test cannot have failed while the suite passed, but the rule is stated on
    # ``named`` alone, so the impossible combination still verdicts on the evidence.
    assert _verdict(0, 1) == "CAUGHT"


def test_the_audit_counts_inconclusive_apart_from_survivors(capsys) -> None:
    """An INCONCLUSIVE run fails, and says so as its own outcome.

    The printed record has to distinguish three states, because a reader who sees "0
    survived" takes it as coverage. An inconclusive case is neither coverage nor a hole;
    it is a measurement that did not happen.
    """
    from scripts import m7_mutation_audit as audit

    cases = (
        audit.Mutation("caught one", "p", ("a",), ("b",), ("t",)),
        audit.Mutation("survived one", "p", ("a",), ("b",), ("t",)),
        audit.Mutation("inconclusive one", "p", ("a",), ("b",), ("t",)),
    )
    verdicts = iter(
        [
            ("CAUGHT", "1 failed  [named 1/1]"),
            ("SURVIVED", "0 failed  [named 0/1]"),
            ("INCONCLUSIVE", "1 failed  [named 0/1]"),
        ]
    )
    original = audit.apply_and_run
    try:
        audit.apply_and_run = lambda mutation: next(verdicts)
        assert audit.main(cases) == 1
    finally:
        audit.apply_and_run = original
    printed = capsys.readouterr().out
    assert "INCONCLUSIVE" in printed
    assert "1 survived, 1 inconclusive" in printed, printed
    assert "0 survived" not in printed, printed


def test_every_mutation_anchor_matches_its_file_exactly_once() -> None:
    """Every anchor in every audit's ``MUTATIONS`` still finds its line, once.

    **This is the assertion that stops "the fix carried the next defect".** Three times
    running, an edit made for one defect silently invalidated an
    anchor written for an earlier one, and each time it had to be found by hand --
    because nothing committed ever ran the anchors. An anchor matching **zero** times is
    a mutation that can never run; one matching **twice** patches two places at once and
    tests neither cleanly. The runner reports both as ``ANCHOR MISSED``, which counts as
    a failure -- so a stale anchor silently turns a green
    record into a failing one, and that record is what every coverage claim in this
    repository rests on.

    It covers the M7, M8, M9, C1 and G2 audits together: all five share one ``Mutation``
    shape and one runner, so they share this failure mode exactly. It costs about
    50 ms -- each distinct file is read once and no subprocess runs.

    **The C1 audit is listed here in the same edit that created it**, which is the
    rule this test exists to make enforceable: an audit added without being registered
    here is an audit whose anchors nothing checks, and the three rounds that motivated
    this test are exactly what that looks like a milestone later.

    The line-ending join is the runner's own rather than a re-derivation: a file written
    CRLF has to be searched with CRLF or every multi-line anchor misses.
    """
    from scripts.c1_mutation_audit import MUTATIONS as C1_MUTATIONS
    from scripts.g2_mutation_audit import MUTATIONS as G2_MUTATIONS
    from scripts.m7_mutation_audit import MUTATIONS as M7_MUTATIONS
    from scripts.m8_mutation_audit import MUTATIONS as M8_MUTATIONS
    from scripts.m9_mutation_audit import MUTATIONS as M9_MUTATIONS

    crlf = chr(13) + chr(10)
    sources: dict[str, str] = {}
    problems: list[str] = []
    for audit, mutations in (
        ("m7", M7_MUTATIONS),
        ("m8", M8_MUTATIONS),
        ("m9", M9_MUTATIONS),
        ("c1", C1_MUTATIONS),
        ("g2", G2_MUTATIONS),
    ):
        assert mutations, audit
        for mutation in mutations:
            if mutation.path not in sources:
                with open(mutation.path, newline="", encoding="utf-8") as handle:
                    sources[mutation.path] = handle.read()
            source = sources[mutation.path]
            joiner = crlf if crlf in source else chr(10)
            found = source.count(joiner.join(mutation.before))
            if found != 1:
                problems.append(
                    f"{audit}: {found} matches for {mutation.label!r} "
                    f"in {mutation.path}"
                )
            # A replacement identical to its anchor is a sabotage that changes nothing:
            # every suite passes it and the record scores it as a survivor for ever.
            if mutation.before == mutation.after:
                problems.append(f"{audit}: {mutation.label!r} patches nothing")
    assert not problems, "stale mutation anchors:" + chr(10) + chr(10).join(problems)


@pytest.mark.perf
def test_the_audit_reports_which_named_test_caught_a_real_mutation() -> None:
    """The ``named`` evidence itself, not just the rule that consumes it.

    ``_verdict``'s decision rule was fenced while the thing feeding it was left
    unfenced: the ``FAILED``-line parse and the ``named`` sum both survived sabotage
    with 409
    green. Every verdict in every audit record is now a function of ``named``, so an
    always-zero parse turns every CAUGHT into an INCONCLUSIVE and an always-full one
    turns every SURVIVED into a CAUGHT -- silently reclassifying the whole history.

    This is a **round trip through the real runner**: a genuine sabotage of the
    instrument, run against the whole suite, whose named test certainly fails. It shells
    out one full suite run, which is why it carries the ``perf`` mark -- still in the
    default suite by this project's convention, deselectable with ``-m 'not perf'``.
    """
    import os

    from scripts.m7_mutation_audit import apply_and_run
    from scripts.m9_mutation_audit import MUTATIONS

    # This test shells out to a full suite run, and that run contains this test. Without
    # the marker ``apply_and_run`` sets on its child, it would re-enter itself once per
    # level and spawn pytest processes without bound. It is NOT a weakening: every
    # ordinary invocation of the suite has the variable unset and runs the body below.
    if os.environ.get("APEX_MUTATION_AUDIT"):
        pytest.skip(
            "nested inside a mutation-audit run; the outer invocation covers it"
        )

    case = next(
        mutation
        for mutation in MUTATIONS
        if mutation.label == "male Prey are counted in the denominators too"
    )
    with open(case.path, newline="", encoding="utf-8") as handle:
        before = handle.read()
    verdict, detail = apply_and_run(case)
    with open(case.path, newline="", encoding="utf-8") as handle:
        assert handle.read() == before, "apply_and_run failed to revert its own patch"

    assert verdict == "CAUGHT", (verdict, detail)
    assert "[named 1/1]" in detail, detail
    # The count in the detail line IS the evidence the verdict was taken from: a parse
    # that found nothing would print 0/1 here and read INCONCLUSIVE above.
    assert "named 0/" not in detail, detail


@pytest.mark.arms
@pytest.mark.skipif(not fixtures.grid_is_present(), reason=fixtures.skip_reason())
def test_the_report_prints_the_delivered_counts_without_gluing_them(capsys) -> None:
    """The printer, run at the DELIVERED magnitudes, from the committed file.

    **This is the assertion every earlier fence was missing.** The contrast row's two
    count fields ran together at the real numbers -- ``all six arms`` printed
    ``233/1994610/4675``, which a reader cannot take apart because it parses equally as
    ``233/1994, 610/4675`` -- and the defect sat undetected through three rounds of
    checking, *inside the table created to carry its own event counts*. It survived its
    own fence because that fence was built from two-digit hand-made counts where the
    delivered ones are four-digit: check against production scale, not test scale, which
    is the same trap this project already hit at ``atol=1e-5`` against a real error of
    1.7e-4.

    So this drives the printer with the **committed tallies** through ``--from-tallies``
    -- no replay, about a second -- and asserts every count field on every row is
    recoverable as its own whitespace-separated token. A width that is one column too
    narrow at 4,610 fails here and cannot fail anywhere cheaper.
    """
    from scripts import m9_pregnancy_predation as instrument

    assert instrument.TALLY_PATH.is_file(), instrument.TALLY_PATH
    assert (
        instrument.main(["--from-tallies", str(instrument.TALLY_PATH)]) == 0
    ), "the committed tallies must reprint"
    printed = capsys.readouterr().out

    # Nothing was replayed and nothing was rewritten.
    assert "REPRINTED from" in printed
    assert "raw integer tallies written" not in printed

    stage_rows = [
        line
        for line in printed.splitlines()
        if line.startswith(("m9_stage", "all six")) and "/" not in line.split()[0]
    ]
    assert len(stage_rows) == 9, stage_rows

    for line in stage_rows:
        fields_on_row = line.split()
        pregnant, other = fields_on_row[-3], fields_on_row[-2]
        if " contrast " in line:
            # Each pair is ONE token holding exactly one slash, and both halves parse.
            for pair in (pregnant, other):
                assert pair.count("/") == 1, (pair, line)
                left, right = pair.split("/")
                assert left.isdigit() and right.isdigit(), (pair, line)
                assert int(left) > 0 and int(right) > 0, (pair, line)
        else:
            assert pregnant.isdigit() and other.isdigit(), line
            assert int(pregnant) > 0 and int(other) > 0, line

    # The headline row at the magnitudes that broke: four digits beside three, still
    # separable. These are the pooled counts of the delivered measurement.
    headline = [line for line in stage_rows if line.startswith("all six")]
    assert len(headline) == 3, headline
    measured_row, control_row, contrast_row = headline
    assert measured_row.split()[-3:-1] == ["233", "4610"], measured_row
    assert control_row.split()[-3:-1] == ["199", "4675"], control_row
    assert contrast_row.split()[-3:-1] == ["233/199", "4610/4675"], contrast_row
    # The glued forms the defect produced must appear nowhere in the output.
    assert "233/1994610/4675" not in printed
    assert "153/1252801/2841" not in printed

    # Every per-arm row starts inside the column its header names, which is N3: the
    # longest label is 25 characters ("measured m9_stage_a/seed0") and the field was 22.
    header = next(
        line for line in printed.splitlines() if line.startswith("condition / arm")
    )
    ratio_column = header.index("preg/1k")
    for name, _ in instrument.CONDITIONS:
        for run in instrument._runs():
            row = next(
                line
                for line in printed.splitlines()
                if line.startswith(f"{name} {run[5:]} ")
            )
            assert len(row.split()[0]) + len(row.split()[1]) < ratio_column, row
            # The first numeric field has to sit under the header's own column.
            assert row[:ratio_column].strip().endswith(run[5:]), row

    # And the delivered figures the deliverable quotes come out of this same print.
    for figure in ("1.295", "1.104", "1.173", "0.967", "1.423"):
        assert figure in printed, figure
    # 1473, not the 1,470 the deliverable first carried: that figure was derived by
    # hand from a se rounded to 0.0987, and the committed code computes it from the
    # counts, so the code's figure is the one quoted.
    assert "a contrast of this size clears 1 at 1473 episodes" in printed, printed


def test_reprinting_cannot_overwrite_the_file_it_reads(tmp_path) -> None:
    """``--from-tallies`` is a read; combining it with ``--tallies`` is refused.

    The one combination that could turn a one-second check into a silent rewrite of a
    54-minute measurement. It is refused rather than resolved, because a resolution --
    "the write wins", "the read wins" -- is a rule somebody has to remember.
    """
    from scripts import m9_pregnancy_predation as instrument

    with pytest.raises(AssertionError, match="cannot be combined"):
        instrument.main(
            [
                "--from-tallies",
                str(instrument.TALLY_PATH),
                "--tallies",
                str(tmp_path / "clobbered.json"),
            ]
        )
    assert not (tmp_path / "clobbered.json").exists()

    # A tallies file whose blocks disagree with the runs on disk is refused rather
    # than reprinted: it describes an arena this checkout cannot build.
    payload = json.loads(instrument.TALLY_PATH.read_text(encoding="utf-8"))
    payload["conditions"][0]["arms"][0]["reproduction"]["gestation_steps"] = 999
    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AssertionError, match="disagrees with the run"):
        instrument.main(["--from-tallies", str(forged)])
