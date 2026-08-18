"""Environment tests: PettingZoo API conformance, sensory layout and rewards."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, fields, replace
from typing import NamedTuple

import numpy as np
import pytest

from src.envs import observation as obs
from src.envs import rewards as rewards_module
from src.envs.core_env import (
    ACTION_DIM,
    DECISION_HZ,
    DT,
    EVASION_RADIUS,
    FOOD_CLEARANCE,
    FRAME_SKIP,
    STRIKE_RANGE,
    ApexMatrixEnv,
    MetabolismConfig,
)
from src.envs.observation import (
    ARENA_SIZE,
    NUM_BEAMS,
    OBS_DIM,
    EntityType,
    IdentityConfig,
    Occluders,
    WorldState,
    build_observation,
    cast_rays,
    collect_occluders,
)
from src.envs.rewards import (
    CAPTURE_REWARD,
    DEATH_PENALTY,
    EVASION_REWARD,
    GRAZING_REWARD,
    HERD_PROXIMITY_COEF,
    HERD_RADIUS,
    HERD_THREAT_RADIUS,
    PACK_PROXIMITY_COEF,
    PACK_RADIUS,
    PREDATOR_ENERGY_DECAY,
    PREY_SURVIVAL_REWARD,
    STARVATION_PENALTY,
    SURVIVAL_ENERGY_COEF,
    RewardEvents,
    _herd_normalizer,
    compute_rewards,
    herd_proximity_bonus,
    herd_proximity_bonuses,
    pack_proximity_bonus,
    pack_proximity_bonuses,
)

# Milestone 8's identity one-hot is 8 floats wide, the largest team the shipped 4+8
# roster has. Several arenas below run 5+9, 8+16 or 32+64 -- balance sweeps at high
# density, the observation-parity check at production scale, and the throughput
# guards -- and no 8-wide one-hot can describe them, so a WorldState refuses to build
# one rather than hand an agent a block that cannot say which animal it is. Those
# arenas declare no identity channel, which is a statement about the arena and not a
# way around the guard: the width stays OBS_DIM and the block stays present and
# zeroed, so every shape these tests assert is the shipped one.
NO_IDENTITY = IdentityConfig(visible=False)

SEED = 7


@pytest.fixture
def env() -> ApexMatrixEnv:
    """Return a freshly reset environment with a deterministic seed."""
    environment = ApexMatrixEnv(max_cycles=64)
    environment.reset(seed=SEED)
    return environment


def random_actions(environment: ApexMatrixEnv, rng: np.random.Generator) -> dict:
    """Return a uniform random action for every live agent."""
    return {
        agent_id: rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
        for agent_id in environment.agents
    }


def test_reset_populates_every_agent(env: ApexMatrixEnv) -> None:
    """Reset yields one observation and one info entry per possible agent."""
    observations, infos = env.reset(seed=SEED)
    assert env.agents == env.possible_agents
    assert set(observations) == set(env.possible_agents)
    assert set(infos) == set(env.possible_agents)
    assert len(env.agents) == env.num_predators + env.num_prey


def test_observation_shape_dtype_and_bounds(env: ApexMatrixEnv) -> None:
    """Observations are ``(OBS_DIM,)`` float32, finite and inside the space."""
    observations, _ = env.reset(seed=SEED)
    for agent_id, observation in observations.items():
        assert observation.shape == (OBS_DIM,)
        assert observation.dtype == np.float32
        assert np.isfinite(observation).all()
        assert env.observation_space(agent_id).contains(observation)


def test_action_space_is_bounded_box(env: ApexMatrixEnv) -> None:
    """Every agent shares a Box(4) action space bounded in [-1, 1]."""
    for agent_id in env.possible_agents:
        space = env.action_space(agent_id)
        assert space.shape == (ACTION_DIM,)
        assert space.dtype == np.float32
        assert np.allclose(space.low, -1.0)
        assert np.allclose(space.high, 1.0)


def test_step_returns_five_aligned_dicts(env: ApexMatrixEnv) -> None:
    """Step returns obs/reward/termination/truncation/info keyed by live agents."""
    rng = np.random.default_rng(SEED)
    expected = set(env.agents)
    observations, rewards, terminations, truncations, infos = env.step(
        random_actions(env, rng)
    )
    for payload in (observations, rewards, terminations, truncations, infos):
        assert set(payload) == expected
    assert all(isinstance(value, float) for value in rewards.values())
    assert all(isinstance(value, bool) for value in terminations.values())


def test_frame_skip_advances_three_physics_ticks(env: ApexMatrixEnv) -> None:
    """One decision step advances FRAME_SKIP ticks of 30 Hz physics."""
    assert FRAME_SKIP == 3
    agent = env.world.agents["predator_0"]
    agent.orientation = 0.0
    agent.position[:] = (100.0, 100.0)
    agent.velocity[:] = (0.0, 0.0)
    start_x = float(agent.position[0])

    thrust = np.array([1.0, 0.0, -1.0, -1.0], dtype=np.float32)
    env.step({agent_id: thrust for agent_id in env.agents})
    assert float(agent.position[0]) > start_x


def test_agents_stay_inside_arena(env: ApexMatrixEnv) -> None:
    """Full-thrust agents are clamped inside the 200m x 200m bounds."""
    for _ in range(40):
        actions = {
            agent_id: np.array([1.0, 0.2, 1.0, -1.0], dtype=np.float32)
            for agent_id in env.agents
        }
        env.step(actions)
        if not env.agents:
            break
    positions = np.stack([agent.position for agent in env.world.agents.values()])
    assert positions.min() >= 0.0
    assert positions.max() <= ARENA_SIZE


def test_episode_truncates_at_max_cycles() -> None:
    """The episode truncates exactly at max_cycles and empties the agent list."""
    environment = ApexMatrixEnv(max_cycles=5)
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    truncations: dict[str, bool] = {}
    for _ in range(5):
        _, _, _, truncations, _ = environment.step(random_actions(environment, rng))
    assert any(truncations.values())
    assert environment.agents == []
    assert environment.step({}) == ({}, {}, {}, {}, {})


def test_reset_is_deterministic_given_a_seed() -> None:
    """Two environments seeded alike produce identical observations."""
    first, second = ApexMatrixEnv(), ApexMatrixEnv()
    left, _ = first.reset(seed=123)
    right, _ = second.reset(seed=123)
    for agent_id, observation in left.items():
        np.testing.assert_array_equal(observation, right[agent_id])


def test_no_nan_over_a_long_rollout() -> None:
    """A 200-step random rollout keeps every observation and reward finite."""
    environment = ApexMatrixEnv(max_cycles=1000)
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    for _ in range(200):
        if not environment.agents:
            break
        observations, rewards, _, _, _ = environment.step(
            random_actions(environment, rng)
        )
        assert all(np.isfinite(value).all() for value in observations.values())
        assert all(np.isfinite(value) for value in rewards.values())


def _sensor_world() -> WorldState:
    """Return a hand-built world with one entity of each class on a cardinal beam.

    The sensing predator sits at the centre facing +x, so beams 0/4/8/12 point
    at the Prey, Food, Obstacle and allied Predator respectively. The world is
    structure-of-arrays, so the roster is declared as parallel row arrays rather
    than as free-standing agent objects; velocities, stamina, health, energy and
    cooldown take their defaults exactly as the retired per-agent form did.
    """
    return WorldState(
        agent_ids=["predator_0", "predator_1", "prey_0"],
        teams=[obs.PREDATOR, obs.PREDATOR, obs.PREY],
        positions=np.array(
            [[100.0, 100.0], [100.0, 80.0], [120.0, 100.0]], dtype=np.float32
        ),
        orientations=np.zeros(3, dtype=np.float32),
        obstacle_positions=np.array([[80.0, 100.0]], dtype=np.float32),
        obstacle_radii=np.array([5.0], dtype=np.float32),
        food_positions=np.array([[100.0, 120.0]], dtype=np.float32),
        food_active=np.ones(1, dtype=bool),
    )


def test_beam_directions_sweep_in_22_5_degree_increments() -> None:
    """The sensor array is 16 unit beams at 22.5 degree spacing."""
    directions = obs.beam_directions(0.0)
    assert directions.shape == (NUM_BEAMS, 2)
    angles = np.degrees(np.arctan2(directions[:, 1], directions[:, 0])) % 360.0
    expected = (np.arange(NUM_BEAMS) * obs.BEAM_INCREMENT_DEG) % 360.0
    np.testing.assert_allclose(angles, expected, atol=1e-3)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0, atol=1e-6)


def test_raycast_returns_normalized_distance_and_one_hot_types() -> None:
    """Each cardinal beam resolves the right entity class at the right range."""
    world = _sensor_world()
    occluders = collect_occluders(world)
    distances, one_hot = cast_rays(
        world.agents["predator_0"].position,
        0.0,
        occluders,
        exclude_row=occluders.agent_rows["predator_0"],
    )
    assert distances.shape == (NUM_BEAMS,)
    assert one_hot.shape == (NUM_BEAMS, obs.NUM_ENTITY_TYPES)

    surface = {
        0: (EntityType.PREY, 20.0 - obs.AGENT_RADIUS),
        4: (EntityType.FOOD, 20.0 - obs.FOOD_RADIUS),
        8: (EntityType.OBSTACLE, 15.0),
        12: (EntityType.PREDATOR, 20.0 - obs.AGENT_RADIUS),
    }
    for beam, (entity, distance) in surface.items():
        assert one_hot[beam].sum() == pytest.approx(1.0)
        assert int(one_hot[beam].argmax()) == int(entity) - 1
        assert distances[beam] == pytest.approx(distance / obs.MAX_RAY_RANGE, abs=1e-3)

    # A beam with nothing in it reports maximum range and an all-zero one-hot.
    assert distances[2] == pytest.approx(1.0)
    assert one_hot[2].sum() == 0.0


def test_sensing_agent_does_not_detect_itself() -> None:
    """Excluding the sensor row keeps an agent out of its own raycast."""
    world = _sensor_world()
    occluders = collect_occluders(world)
    sensor = world.agents["predator_0"]
    distances, _ = cast_rays(
        sensor.position, 0.0, occluders, exclude_row=occluders.agent_rows["predator_0"]
    )
    assert distances.min() > 0.0


def test_observation_block_widths_sum_to_the_vector_length() -> None:
    """The six documented blocks tile the 155-element vector exactly."""
    assert (
        obs.SELF_STATE_DIM
        + obs.RAYCAST_DIM
        + obs.DENSITY_DIM
        + obs.GLOBAL_DIM
        + obs.IDENTITY_DIM
        + obs.REPRO_DIM
        == OBS_DIM
    )
    # Milestone 8's identity block is APPENDED, not inserted, and this is where that is
    # pinned: every index the ablations and the saturation audit compute off
    # ``SELF_STATE_DIM + RAYCAST_DIM`` still points at the float it pointed at when the
    # vector was 136 wide. Inserting it would silently renumber the density block.
    assert obs.IDENTITY_START == 144
    assert obs.IDENTITY_DIM == 8
    # Milestone 9's reproduction block is appended after the identity one-hot for the
    # same reason, and the identity block moved only because the DENSITY block widened
    # under it -- the sixth neighbour field. That is the Milestone 6 shape of change,
    # not the Milestone 8 one, and both blocks after the density one shift with it.
    assert obs.REPRO_START == 152
    assert obs.REPRO_DIM == 3
    # The density block is 8 ranked neighbours at five fields each as of Milestone 6 --
    # distance, bearing, health, closing, crossing -- so widening one without the other
    # is a mismatch rather than a silent reinterpretation of the block.
    assert obs.DENSITY_DIM == 2 * obs.NEIGHBORS_PER_TEAM * obs.NEIGHBOR_FIELDS
    assert obs.NEIGHBOR_FIELDS == 6
    assert obs.DENSITY_DIM == 48
    assert OBS_DIM == 155
    world = _sensor_world()
    vector = build_observation("predator_0", world)
    assert vector.shape == (OBS_DIM,)
    assert vector.dtype == np.float32
    raycast = vector[obs.SELF_STATE_DIM : obs.SELF_STATE_DIM + obs.RAYCAST_DIM]
    assert raycast.shape == (obs.RAYCAST_DIM,)
    assert ((raycast >= 0.0) & (raycast <= 1.0)).all()


def test_build_observation_accepts_prebuilt_geometry() -> None:
    """Passing shared geometry yields the same vector as rebuilding it."""
    world = _sensor_world()
    occluders = collect_occluders(world)
    teams = obs.collect_team_geometry(world)
    np.testing.assert_array_equal(
        build_observation("predator_0", world),
        build_observation("predator_0", world, occluders, teams),
    )


def test_empty_world_raycast_reports_no_hits() -> None:
    """An arena with no geometry produces max-range, all-zero-type beams."""
    empty = Occluders(
        centers=np.zeros((0, 2), dtype=np.float32),
        radii=np.zeros((0,), dtype=np.float32),
        types=np.zeros((0,), dtype=np.int64),
        agent_rows={},
    )
    distances, one_hot = cast_rays(np.zeros(2, dtype=np.float32), 0.0, empty)
    np.testing.assert_allclose(distances, 1.0)
    assert one_hot.sum() == 0.0


def test_predator_reward_pays_capture_and_energy_decay() -> None:
    """A lone capture is worth the capture bonus minus the energy tick.

    ``capture_credit`` is what pays, and ``captures`` pays nothing at all. That is
    the load-bearing half: the count credits one predator per dead prey so the
    kills metric still works, while the share is what the damage was worth. Point
    ``predator_reward`` at ``events.captures`` instead and the second block below
    fails -- a predator that finished a kill it barely touched would collect a whole
    CAPTURE_REWARD, and the ally that did the work would collect a second one.
    """
    world = _sensor_world()
    events = {
        "predator_0": RewardEvents(captures=1, capture_credit=1.0),
        "predator_1": RewardEvents(),
        "prey_0": RewardEvents(captured=True),
    }
    rewards = compute_rewards(world, events)
    assert rewards["predator_0"] == pytest.approx(
        CAPTURE_REWARD + PREDATOR_ENERGY_DECAY
    )
    assert rewards["prey_0"] == pytest.approx(DEATH_PENALTY)

    # The kill count on its own buys nothing, and the share on its own buys
    # everything. Only one of the two is a price.
    counted_only = compute_rewards(world, {"predator_0": RewardEvents(captures=1)})
    assert counted_only["predator_0"] == pytest.approx(PREDATOR_ENERGY_DECAY)
    shared_only = compute_rewards(
        world, {"predator_0": RewardEvents(capture_credit=1.0)}
    )
    assert shared_only["predator_0"] == pytest.approx(
        CAPTURE_REWARD + PREDATOR_ENERGY_DECAY
    )


def test_prey_reward_sums_survival_grazing_and_evasion() -> None:
    """Living Prey accumulate survival, grazing and evasion credit together."""
    world = _sensor_world()
    events = {"prey_0": RewardEvents(grazed=True, evaded_strike=True)}
    rewards = compute_rewards(world, events)
    assert rewards["prey_0"] == pytest.approx(
        PREY_SURVIVAL_REWARD + GRAZING_REWARD + EVASION_REWARD
    )


def test_pack_proximity_bonus_requires_an_ally() -> None:
    """Encirclement credit is zero for a lone hunter and positive for a pack."""
    world = _sensor_world()
    predator = world.agents["predator_0"]
    world.agents["prey_0"].position[:] = (110.0, 100.0)

    world.agents["predator_1"].alive = False
    assert pack_proximity_bonus(predator, world) == pytest.approx(0.0)

    world.agents["predator_1"].alive = True
    world.agents["predator_1"].position[:] = (105.0, 105.0)
    assert pack_proximity_bonus(predator, world) > 0.0


def test_strike_captures_prey_inside_the_frontal_arc() -> None:
    """A strike inside the arc wounds; a second one kills. One hit no longer does.

    Milestone 3b turned the instant kill into damage, and this is the test that
    pins the difference. The first swing removes exactly ``strike_damage`` health
    and leaves the Prey alive, in the episode, and earning its ordinary survival
    tick -- not a death penalty. The second, once the cooldown has expired, empties
    it. Restore ``world.health[victims] = 0.0`` and the wounded block fails; make a
    strike deal no damage and the kill block does.

    The Prey is re-parked every step because it drifts once wounded, and because
    ``STRIKE_COOLDOWN_STEPS`` means the second resolved swing is 10 decision steps
    after the first -- measured, landing steps ``[1, 11, 21, ...]``, not the 11 this
    docstring claimed through Milestone 3b.
    """
    environment = ApexMatrixEnv(
        num_predators=1, num_prey=1, num_obstacles=0, num_food=0, max_cycles=64
    )
    environment.reset(seed=SEED)
    world = environment.world
    predator = world.agents["predator_0"]
    prey = world.agents["prey_0"]
    damage = environment.metabolism.strike_damage
    assert damage < obs.MAX_HEALTH, "one strike would still be an instant kill"

    def park() -> None:
        """Hold both agents in strike geometry, at rest."""
        predator.position[:] = (100.0, 100.0)
        predator.velocity[:] = 0.0
        predator.orientation = 0.0
        prey.position[:] = (103.0, 100.0)
        prey.velocity[:] = 0.0

    park()
    strike = np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)
    _, rewards, terminations, _, infos = environment.step(
        {"predator_0": strike, "prey_0": REST_ACTION}
    )
    # Wounded, not captured. The health arithmetic is absolute, so a strike that
    # deals the wrong amount fails here rather than somewhere downstream.
    assert infos["predator_0"]["captures"] == 0
    assert infos["predator_0"]["damage_dealt"] == pytest.approx(damage)
    assert infos["predator_0"]["capture_credit"] == pytest.approx(0.0)
    assert prey.health == pytest.approx(obs.MAX_HEALTH - damage, abs=1e-4)
    assert prey.alive is True
    assert terminations["prey_0"] is False
    assert rewards["prey_0"] == pytest.approx(PREY_SURVIVAL_REWARD)
    assert rewards["predator_0"] == pytest.approx(PREDATOR_ENERGY_DECAY)

    swings = 1
    while environment.agents and prey.alive:
        park()
        _, rewards, terminations, _, infos = environment.step(
            {"predator_0": strike, "prey_0": REST_ACTION}
        )
        if infos["predator_0"]["damage_dealt"] > 0.0:
            swings += 1
    assert swings == 2, "a healthy prey should take exactly two landed strikes"
    assert infos["predator_0"]["captures"] == 1
    # The lone killer dealt all of the damage, so it takes the whole capture.
    assert infos["predator_0"]["capture_credit"] == pytest.approx(1.0)
    assert terminations["prey_0"] is True
    assert rewards["prey_0"] == pytest.approx(DEATH_PENALTY)
    assert rewards["predator_0"] >= CAPTURE_REWARD + PREDATOR_ENERGY_DECAY
    assert environment.agents == ["predator_0"]
    assert prey.alive is False


def test_failed_strike_credits_nearby_prey_with_evasion() -> None:
    """A strike into empty space pays evasion credit to Prey within range."""
    environment = ApexMatrixEnv(
        num_predators=1, num_prey=1, num_obstacles=0, num_food=0, max_cycles=32
    )
    environment.reset(seed=SEED)
    predator = environment.world.agents["predator_0"]
    prey = environment.world.agents["prey_0"]
    predator.position[:] = (100.0, 100.0)
    predator.velocity[:] = 0.0
    predator.orientation = 0.0
    prey.position[:] = (100.0, 108.0)  # Beside the predator, outside the arc.
    prey.velocity[:] = 0.0

    _, rewards, terminations, _, infos = environment.step(
        {
            "predator_0": np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32),
            "prey_0": np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32),
        }
    )
    assert infos["predator_0"]["captures"] == 0
    assert infos["prey_0"]["evaded_strike"] is True
    assert terminations["prey_0"] is False
    assert rewards["prey_0"] == pytest.approx(PREY_SURVIVAL_REWARD + EVASION_REWARD)
    assert predator.cooldown > 0


def test_grazing_consumes_a_food_node() -> None:
    """A Prey trigger next to food deactivates the node and pays the bonus."""
    environment = ApexMatrixEnv(
        num_predators=0, num_prey=1, num_obstacles=0, num_food=1, max_cycles=32
    )
    environment.reset(seed=SEED)
    prey = environment.world.agents["prey_0"]
    prey.position[:] = (100.0, 100.0)
    prey.velocity[:] = 0.0
    environment.world.food_positions[0] = (102.0, 100.0)

    _, rewards, _, _, infos = environment.step(
        {"prey_0": np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)}
    )
    assert infos["prey_0"]["grazed"] is True
    assert not environment.world.food_active.any()
    assert rewards["prey_0"] == pytest.approx(PREY_SURVIVAL_REWARD + GRAZING_REWARD)


# --- Milestone 3c: parity tolerances, measured not assumed -------------------
#
# Every figure below comes from ``scripts/obs_parity_distribution.py``: 40 seeds x
# 20 steps at both rosters, plus 120 seeds x 30 steps at 96 agents, i.e. ~5.5M
# beam-agent comparisons. The raycast parity defect was originally closed on a
# single 96-agent measurement of 5.245e-06; that is one draw from this
# distribution, and the distribution does not support it.
#
# The three blocks are different in kind and are asserted differently.
#
# * ``density`` -- the 24 floats Milestone 3c widened, health included -- is
#   **exact**: 0.00e+00 at both rosters over 4,400 snapshots. It is a division by
#   MAX_HEALTH and a sort, with no geometry in it. Asserted exactly.
# * ``self state`` is one ulp at unit scale, 5.96e-08 at both rosters, never more.
# * ``ray distance`` is the block that defect was in, and its deviation is **not**
#   proportional to float epsilon. The resolved distance is
#   ``projection - sqrt(discriminant)``, and ``d sqrt(x) / dx`` diverges as x -> 0,
#   so on a near-tangential beam a 1-ulp difference in the beam direction is
#   amplified arbitrarily. Measured: every one of the eight largest deviations is a
#   grazing hit with discriminant <= 9.8e-04 against ``r^2 = 2.25``, and two of them
#   are exact tangencies. That is why the bound has the form
#   ``sqrt(k * ulp(projection^2)) / MAX_RAY_RANGE`` rather than ``k * eps``, and why
#   1e-5 was never going to hold.
#
# A resolved hit has ``|projection| <= MAX_RAY_RANGE + AGENT_RADIUS``, which caps
# ``ulp(projection^2)``. ``k = 16`` is an allowance, not a derivation: the
# discriminant is built from five float operations that differ in association order
# between the two paths. What is derived is the square root, and the empirical
# check on the allowance is that it lands 2.31x above the largest deviation in
# 5.5M samples, whose maximum stopped growing between 1.0k and 2.5k exceedances
# (4.5091e-04 at both).
DENSITY_TOLERANCE = 0.0
SELF_STATE_TOLERANCE = 1e-7
RAY_DISTANCE_TOLERANCE = float(
    np.sqrt(16.0 * np.spacing(np.float32((obs.MAX_RAY_RANGE + obs.AGENT_RADIUS) ** 2)))
    / obs.MAX_RAY_RANGE
)
# Beams on which the two paths resolve *different geometry* -- a hit one sees and
# the other does not. This is its categorical half and no tolerance addresses it:
# the type block is exactly 0.0 or 1.0. Measured rate is 8 beam-agent cases in 5.5M
# at 96 agents (1.4e-06) and 1 in 154k at 12; the rollout below compares ~23k beams
# at 96 agents, so the expectation is 0.03 and an allowance of 2 is ~60x that.
# It is not zero because zero is false, and a test that asserts a false thing
# passes only on the seeds where the defect happens to be absent -- which is the
# exact shape the original failure took. Every structural break tried against
# this test moves hundreds of beams, not two.
CATEGORICAL_BEAM_ALLOWANCE = 2
# A second statistic on the same block, because the max above cannot do this job and
# saying so is the point. Being set by tangency amplification, it is ~1e-3, and a
# **systematic** error hides comfortably underneath: verified, every batched distance
# scaled by 1.001 -- 60 mm at 60 m range -- peaks at 9.984e-04 and passes it. The
# share of resolved beams agreeing to within one ulp does not see the tail at all.
# Measured unmutated: 0.9490 at 12 agents and 0.9368 at 96 in this test's own
# rollout, 0.9420 over 243,773 beams across 20 seeds -- a 1.2% spread across three
# sample sizes. A uniform scaling of 1.000002, i.e. 0.12 mm at 60 m and 2 parts per
# million, drops it to 0.4466 / 0.6006 / 0.6244. So a floor of 0.85 catches a
# systematic distance error some 500x smaller than the max bound can, and the two
# assertions together cover both error modes.
RAY_DISTANCE_ULP = 1e-6
RAY_DISTANCE_AGREEING_SHARE = 0.85

_SELF_BLOCK = slice(0, obs.SELF_STATE_DIM)
_RAY_DISTANCE_BLOCK = slice(obs.SELF_STATE_DIM, obs.SELF_STATE_DIM + NUM_BEAMS)
_RAY_TYPE_BLOCK = slice(
    obs.SELF_STATE_DIM + NUM_BEAMS, obs.SELF_STATE_DIM + obs.RAYCAST_DIM
)
_DENSITY_BLOCK = slice(
    obs.SELF_STATE_DIM + obs.RAYCAST_DIM,
    obs.SELF_STATE_DIM + obs.RAYCAST_DIM + obs.DENSITY_DIM,
)


def _compare_observation_paths(world, agent_ids):
    """Compare both observation builders and return per-block worst deviations.

    Returns ``(worst, categorical_beams, resolved)`` where ``worst`` maps block name
    to the largest absolute deviation seen, ``categorical_beams`` counts beams the
    two paths resolved to different entity types, and ``resolved`` is every distance
    deviation on a beam that both paths resolved to the same hit -- the sample the
    agreement share is taken over.
    """
    batched = obs.build_observations(world, agent_ids)
    worst = {"self": 0.0, "ray distance": 0.0, "density": 0.0}
    categorical = 0
    resolved: list[float] = []
    for agent_id in agent_ids:
        reference = build_observation(agent_id, world)
        got = batched[agent_id]
        types = np.abs(
            got[_RAY_TYPE_BLOCK].reshape(NUM_BEAMS, obs.NUM_ENTITY_TYPES)
            - reference[_RAY_TYPE_BLOCK].reshape(NUM_BEAMS, obs.NUM_ENTITY_TYPES)
        ).max(axis=1)
        agreeing = types < 0.5
        categorical += int((~agreeing).sum())
        for name, block in (
            ("self", _SELF_BLOCK),
            ("density", _DENSITY_BLOCK),
        ):
            deviation = np.abs(got[block] - reference[block]).max()
            worst[name] = max(worst[name], float(deviation))
        # Distances only on beams both paths resolved the same way. Folding a
        # categorical case's 1.0-scale deviation into a numeric tolerance would
        # inflate that tolerance by four orders of magnitude to hide a defect of a
        # completely different kind -- the dilution error this project has now made
        # twice, on `killers per kill` and on `P(fire | prey in wedge)`.
        if agreeing.any():
            deviation = np.abs(
                got[_RAY_DISTANCE_BLOCK] - reference[_RAY_DISTANCE_BLOCK]
            )[agreeing]
            worst["ray distance"] = max(worst["ray distance"], float(deviation.max()))
            # The agreement share is taken over beams that actually resolved
            # something. A beam that hit nothing is 1.0 in both paths by
            # construction, and padding the sample with those would let a real
            # distance error dilute below any threshold -- three quarters of all
            # beams hit nothing at this population.
            hit = (
                reference[_RAY_TYPE_BLOCK]
                .reshape(NUM_BEAMS, obs.NUM_ENTITY_TYPES)
                .max(axis=1)
                > 0.5
            )
            resolved.extend(deviation[hit[agreeing]].tolist())
    return worst, categorical, resolved


@pytest.mark.parametrize(
    ("num_predators", "num_prey"),
    [(4, 8), (32, 64)],
    ids=["12_agents", "96_agents"],
)
def test_batched_observations_match_the_reference_implementation(
    num_predators: int, num_prey: int
) -> None:
    """The vectorized pass agrees with the per-agent reference builder.

    The invariant that holds the two observation paths together, and the reason a layout
    change is safe to make: Milestone 3c widened the density block in both and Milestone
    6 widened it again, and a channel added to one path and not the other fails here. It
    has already earned that: the motion channels landed one ulp apart between the paths
    -- 7.5e-09 on closing, 1.5e-08 on crossing, against a density tolerance of exactly
    zero -- because a Python float is a *weak* scalar under NEP 50 and the reference
    builder was dividing in float32 while the batched pass divided in float64.

    **Runs at 96 agents as well as 12, and that is the whole point.** The original
    version ran only at 12, asserted ``atol=1e-5``, and never visited the scale
    where the raycast block exceeds that in half of all snapshots. Each block now
    carries the tolerance its own arithmetic supports: the density block including
    every health slot is asserted **exactly**, the self-state block at one ulp, and
    the raycast distances at a bound derived from the square root that produces
    them. See the constants above for the measurements, and
    ``scripts/obs_parity_distribution.py`` for the command.

    The rollout is compared at every step rather than only at the end, so the
    categorical-disagreement count is drawn from ~23k beams instead of 1.5k.
    """
    environment = ApexMatrixEnv(
        num_predators=num_predators,
        num_prey=num_prey,
        max_cycles=1000,
        # The 96-agent leg has 64 Prey and cannot carry an 8-wide identity one-hot. The
        # block is still present and still compared by both paths -- it is 8 zeros
        # rather than 8 absent floats -- so this test still holds the two builders
        # together across the whole 144-wide vector at production scale.
        identity=IdentityConfig(visible=num_prey <= 8 and num_predators <= 8),
    )
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    world = environment.world

    categorical = 0
    resolved: list[float] = []
    for _ in range(15):
        environment.step(random_actions(environment, rng))
        assert environment.agents, "the roster emptied before the parity window closed"
        worst, disagreeing, hits = _compare_observation_paths(world, environment.agents)
        categorical += disagreeing
        resolved.extend(hits)
        assert worst["density"] <= DENSITY_TOLERANCE, worst
        assert worst["self"] <= SELF_STATE_TOLERANCE, worst
        assert worst["ray distance"] <= RAY_DISTANCE_TOLERANCE, worst

    # Health is spread across the roster, so a health field paired with the wrong
    # neighbour is visible instead of cancelling on identical full-health values.
    world.health[:] = np.linspace(11.0, 97.0, world.health.size, dtype=np.float32)

    density = obs.SELF_STATE_DIM + obs.RAYCAST_DIM
    health_slots = np.arange(
        density + 2, density + obs.DENSITY_DIM, obs.NEIGHBOR_FIELDS
    )
    assert health_slots.size == 2 * obs.NEIGHBORS_PER_TEAM

    worst, disagreeing, hits = _compare_observation_paths(world, environment.agents)
    categorical += disagreeing
    resolved.extend(hits)
    assert worst["density"] <= DENSITY_TOLERANCE, worst
    assert worst["self"] <= SELF_STATE_TOLERANCE, worst
    assert worst["ray distance"] <= RAY_DISTANCE_TOLERANCE, worst

    batched = obs.build_observations(world, environment.agents)
    for agent_id in environment.agents:
        reference = build_observation(agent_id, world)
        np.testing.assert_array_equal(
            batched[agent_id][health_slots], reference[health_slots]
        )
    # And the health channel is actually carrying the spread, not a constant.
    seen = np.concatenate([batched[a][health_slots] for a in environment.agents])
    assert np.unique(seen).size > obs.NEIGHBORS_PER_TEAM

    # Milestone 6's two motion channels, checked the same way and for the same reason:
    # agreement between two paths that both computed a block of zeros is not agreement.
    # The rollout above has every agent moving under random actions, so these must be
    # populated, spread over many distinct values, and of a size worth normalizing.
    motion_slots = np.concatenate(
        [
            np.arange(density + offset, density + obs.DENSITY_DIM, obs.NEIGHBOR_FIELDS)
            for offset in (3, 4)
        ]
    )
    assert motion_slots.size == 4 * obs.NEIGHBORS_PER_TEAM
    motion = np.concatenate([batched[a][motion_slots] for a in environment.agents])
    assert np.unique(motion).size > 4 * obs.NEIGHBORS_PER_TEAM
    assert float(np.abs(motion).max()) > 0.01
    for agent_id in environment.agents:
        reference = build_observation(agent_id, world)
        np.testing.assert_array_equal(
            batched[agent_id][motion_slots], reference[motion_slots]
        )

    # The systematic-bias half of the raycast guard. See RAY_DISTANCE_ULP.
    assert len(resolved) > 100, f"only {len(resolved)} resolved beams to compare"
    share = float(np.mean(np.asarray(resolved) <= RAY_DISTANCE_ULP))
    assert share >= RAY_DISTANCE_AGREEING_SHARE, (
        f"only {share:.4f} of {len(resolved)} resolved beams agree to within "
        f"{RAY_DISTANCE_ULP:g}; a systematic distance error is the reading that "
        "moves this while leaving the maximum inside its tangency bound"
    )

    # The categorical half of the parity defect, bounded rather than assumed
    # away. See the constant.
    assert categorical <= CATEGORICAL_BEAM_ALLOWANCE, (
        f"{categorical} beams resolve to different entity types between the two "
        "observation paths; the measured rate supports at most "
        f"{CATEGORICAL_BEAM_ALLOWANCE} over this rollout"
    )


# --- Milestone 3a: metabolism, starvation and stamina ------------------------

REST_ACTION = np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32)
CRUISE_ACTION = np.array([1.0, 0.0, -1.0, -1.0], dtype=np.float32)
SPRINT_ACTION = np.array([1.0, 0.0, 1.0, -1.0], dtype=np.float32)
# Metabolism with every drain switched off: the pre-Milestone-3a arena, in which
# a Predator lost 20 of 100 energy over a whole episode and nothing could starve
# at all. Used as a control, so that a test claiming something dies is shown to
# be capable of observing something that does not.
NO_METABOLISM = MetabolismConfig(
    base_drain=0.0,
    rest_regen=0.0,
    move_drain=0.0,
    sprint_drain=0.0,
    starvation_health_drain=0.0,
)


def _still_arena(metabolism: MetabolismConfig | None = None) -> ApexMatrixEnv:
    """Return a 1-Predator, 1-Prey arena with nothing to eat and nobody in reach.

    One of each team, because metabolism is symmetric and a test that only ever
    watches a Predator cannot see the half of it that did not exist before. They
    start in opposite corners and never trigger, so neither capture nor grazing
    can interfere with what the drain does.
    """
    environment = ApexMatrixEnv(
        num_predators=1,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=200,
        arena_size=80.0,
        metabolism=metabolism,
    )
    environment.reset(seed=SEED)
    for agent_id, position in (("predator_0", (10.0, 10.0)), ("prey_0", (70.0, 70.0))):
        agent = environment.world.agents[agent_id]
        agent.position[:] = position
        agent.velocity[:] = 0.0
    return environment


def _hold_until_the_end(
    environment: ApexMatrixEnv, action: np.ndarray
) -> dict[str, list[float]]:
    """Hold one action until the episode ends, recording energy per agent per step."""
    world = environment.world
    tracks: dict[str, list[float]] = {
        agent_id: [] for agent_id in environment.possible_agents
    }
    while environment.agents:
        environment.step({agent_id: action for agent_id in environment.agents})
        for agent_id, series in tracks.items():
            series.append(float(world.agents[agent_id].energy))
    return tracks


def test_a_resting_agent_starves_anyway() -> None:
    """Energy declines monotonically for an agent that rests and never eats.

    An explicit design decision, and the property most likely to be
    broken by a later tweak: **rest regeneration is strictly less than the
    baseline drain**, so resting buys time and stamina and never survival. Set
    ``rest_regen`` equal to ``base_drain`` and the recorded sequence goes flat;
    set it higher and the sequence rises. Either way an agent that never eats
    lives out the episode and the last three assertions fail.

    Both teams are checked. Before this milestone the drain was gated on
    ``is_predator`` and Prey energy never moved at all.
    """
    environment = _still_arena()
    metabolism = environment.metabolism
    assert metabolism.rest_regen < metabolism.base_drain

    tracks = _hold_until_the_end(environment, REST_ACTION)
    per_step = (metabolism.base_drain - metabolism.rest_regen) * FRAME_SKIP * DT
    world = environment.world
    for agent_id, series in tracks.items():
        assert series[0] == pytest.approx(obs.MAX_ENERGY - per_step, abs=1e-4)
        assert series[-1] == 0.0
        deltas = np.diff(series)
        # Never a rise anywhere, and a strict fall everywhere above empty.
        assert (deltas <= 1e-6).all(), f"{agent_id} energy rose while resting"
        above_empty = np.asarray(series[:-1]) > 0.0
        assert (deltas[above_empty] < -1e-6).all(), f"{agent_id} energy went flat"

        agent = world.agents[agent_id]
        assert agent.alive is False, f"{agent_id} rested its way to survival"
        assert agent.health == 0.0
    assert world.step < environment.max_cycles


def test_rates_that_make_resting_survivable_are_refused() -> None:
    """``rest_regen >= base_drain`` is rejected at construction, not left to chance.

    The test above asserts the inequality against ``MetabolismConfig()``'s own
    defaults -- which no tuning pass ever edits. The ``metabolism:`` block exists
    precisely so that these numbers get changed in a YAML file, and that was the
    one place the property went unchecked: ``rest_regen: 12.0`` in
    ``configs/default.yaml`` made resting a net gain and left 167/167 tests
    passing. Delete ``MetabolismConfig.__post_init__`` and every ``raises`` below
    fails.
    """
    with pytest.raises(ValueError, match="rest_regen"):
        MetabolismConfig(rest_regen=12.0)
    # Equality is refused too: flat energy is survival by another route.
    with pytest.raises(ValueError, match="rest_regen"):
        MetabolismConfig(base_drain=8.0, rest_regen=8.0)
    # A regen with no baseline drain to sit under is still a net gain.
    with pytest.raises(ValueError, match="rest_regen"):
        MetabolismConfig(base_drain=0.0, rest_regen=1.5)

    # The single admitted equality: metabolism switched off wholesale, which is
    # the NO_METABOLISM control the starvation tests need in order to show their
    # own assertions are capable of observing something that does not die.
    off = MetabolismConfig(base_drain=0.0, rest_regen=0.0)
    assert off.base_drain == off.rest_regen == 0.0
    assert NO_METABOLISM.base_drain == 0.0 and NO_METABOLISM.rest_regen == 0.0
    # And the shipped rates are legal, so the guard is not refusing everything.
    shipped = MetabolismConfig()
    assert shipped.rest_regen < shipped.base_drain


def test_the_refused_config_really_would_have_rested_its_way_to_survival() -> None:
    """What the guard is guarding: measured, not assumed.

    ``rest_regen: 12.0`` is built here by bypassing ``__post_init__``, because the
    guard now refuses the very config whose consequence has to be shown, and then
    run to the end of an episode. The resting agent gains energy on every step and
    ends the episode alive at full health.

    It also climbs **past** ``MAX_ENERGY``, because only the floor at zero is
    clamped on this path -- and observation index 4 then reads exactly 1.0 for an
    agent holding 180 energy. The observation does *not* leave its declared
    ``Box(-1, 1)``: ``build_observation`` clips the whole vector on the way out, so
    the overflow is invisible to the space check and invisible to the policy while
    remaining real in the physics. Saturation, not an out-of-bounds vector, is the
    failure mode of an uncapped energy path here. The inequality is what makes it
    unreachable, which is why it is enforced rather than documented.
    """
    shipped = MetabolismConfig()
    illegal = object.__new__(MetabolismConfig)
    for entry in fields(MetabolismConfig):
        object.__setattr__(illegal, entry.name, getattr(shipped, entry.name))
    object.__setattr__(illegal, "rest_regen", 12.0)
    with pytest.raises(ValueError, match="rest_regen"):
        MetabolismConfig(**asdict(illegal))

    environment = _still_arena(illegal)
    tracks = _hold_until_the_end(environment, REST_ACTION)
    world = environment.world
    for agent_id, series in tracks.items():
        assert (np.diff(series) > 0.0).all(), f"{agent_id} did not gain energy"
        assert series[-1] > obs.MAX_ENERGY, agent_id
        assert world.agents[agent_id].alive is True, agent_id
        assert world.agents[agent_id].health == pytest.approx(obs.MAX_HEALTH)
        # Saturated, not out of bounds: index 4 pins at 1.0 and the space check
        # is blind to the overflow, so the extra energy is real in the physics
        # and invisible to the policy.
        saturated = obs.build_observation(agent_id, world)
        assert saturated[4] == pytest.approx(1.0)
        assert environment.observation_space(agent_id).contains(saturated)
    assert world.step == environment.max_cycles


def _bypass_post_init(**overrides: float) -> MetabolismConfig:
    """Return a MetabolismConfig with ``overrides`` applied and no validation.

    The same trick
    ``test_the_refused_config_really_would_have_rested_its_way_to_survival`` uses, and
    for the same reason: the guard now refuses the very configuration whose
    consequence has to be demonstrated.
    """
    shipped = MetabolismConfig()
    illegal = object.__new__(MetabolismConfig)
    for entry in fields(MetabolismConfig):
        object.__setattr__(illegal, entry.name, getattr(shipped, entry.name))
    for name, value in overrides.items():
        object.__setattr__(illegal, name, value)
    return illegal


def test_rates_that_disarm_damage_or_out_heal_an_attacker_are_refused() -> None:
    """Two Milestone 3b properties a YAML file could destroy with the suite green.

    Both are the same class of defect as ``rest_regen: 12.0``: a plausible-looking
    number that quietly removes the thing being studied.

    * ``strike_damage <= 0`` -- strikes stop removing health, nothing dies of
      predation, and the arms race becomes a starvation study with a predator team
      in it. Zero is also what makes the damage-share division ``0 / 0``, so the
      guard is what keeps every share well-defined rather than silently ``nan``.
      **It is a degeneracy guard and not a magnitude guard:** the consequence is
      demonstrated below with a legal but vanishing 1e-9, which the guard cannot and
      does not refuse, because whether a given damage is "enough to matter" depends
      on the episode length and the roster, neither of which this dataclass knows.
    * healing faster than a lone attacker can damage -- a lone wolf can never kill,
      so packing stops being an advantage and becomes the only possibility, which is
      the sparse-reward trap this whole design is built to avoid. Refused, and
      demonstrated below on a duel that runs to truncation.

    Delete either guard from ``__post_init__`` and the matching ``raises`` fails.
    """
    # Matched on the specific message, not on the field name. ``strike_damage=0``
    # also trips the out-healing guard -- 0 healing is >= 0 damage -- whose message
    # quotes the field, so a loose ``match="strike_damage"`` passes with this guard
    # deleted. That accidental pass was found by deleting it.
    for kwargs in ({"strike_damage": 0.0}, {"strike_damage": -10.0}):
        with pytest.raises(ValueError, match="strike_damage must be positive"):
            MetabolismConfig(**kwargs)
    with pytest.raises(ValueError, match="wounded_speed_floor"):
        MetabolismConfig(wounded_speed_floor=0.0)
    with pytest.raises(ValueError, match="wounded_speed_floor"):
        MetabolismConfig(wounded_speed_floor=1.5)
    with pytest.raises(ValueError, match="health_regen"):
        MetabolismConfig(health_regen=-1.0)
    with pytest.raises(ValueError, match="health_regen_delay"):
        MetabolismConfig(health_regen_delay=-1)
    # Regeneration that undoes a whole strike inside one strike cycle, asserted at
    # the **boundary** and derived from the shipped damage rather than hardcoded.
    #
    # The boundary is where the guard's cadence constant lives, and it was wrong:
    # the guard divided by ``STRIKE_COOLDOWN_STEPS + 1``, so it placed the boundary
    # at strike_damage * 10/11 of the true rate. Restore the ``+ 1`` and the second
    # case below is refused when it must be accepted. Hardcoding 60.0 instead, as
    # this test did through Milestone 3b, silently stopped testing anything the
    # moment strike_damage moved off 50.0.
    shipped = MetabolismConfig()
    breakeven = shipped.strike_damage * DECISION_HZ / obs.STRIKE_COOLDOWN_STEPS
    with pytest.raises(ValueError, match="outpaces"):
        MetabolismConfig(health_regen=breakeven, health_regen_delay=0)
    just_under = MetabolismConfig(health_regen=0.99 * breakeven, health_regen_delay=0)
    assert just_under.health_regen < breakeven
    # The shipped rates are legal, so the guards are not refusing everything.
    assert shipped.strike_damage > 0.0
    assert 0.0 < shipped.wounded_speed_floor <= 1.0
    assert shipped.health_regen_delay > obs.STRIKE_COOLDOWN_STEPS

    # What the first guard is guarding, measured -- at a legal 1e-9 rather than at
    # the refused 0.0, so the arena under test is one the config system would
    # actually build. A crowded arena over 300 steps produces no predation at all
    # and every death is hunger.
    toothless = ApexMatrixEnv(
        num_predators=8,
        num_prey=16,
        identity=NO_IDENTITY,
        num_obstacles=3,
        num_food=6,
        max_cycles=1000,
        arena_size=40.0,
        metabolism=replace(MetabolismConfig(), strike_damage=1e-9),
    )
    toothless.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    kills = 0
    starved = 0
    for _ in range(300):
        if not toothless.agents:
            break
        _, _, _, _, infos = toothless.step(random_actions(toothless, rng))
        kills += sum(info["captures"] for info in infos.values())
        starved += sum(1 for info in infos.values() if info["starved"])
    assert kills == 0, "a vanishing strike_damage still killed something"
    assert starved > 0
    assert int(np.count_nonzero(~toothless.world.alive)) == starved

    # And the second: a predator holding the trigger for a whole episode against a
    # prey that heals faster than the strike cycle removes health never kills it.
    immortal = ApexMatrixEnv(
        num_predators=1,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=200,
        metabolism=_bypass_post_init(health_regen=breakeven, health_regen_delay=0),
    )
    immortal.reset(seed=SEED)
    prey = immortal.world.agents["prey_0"]
    predator = immortal.world.agents["predator_0"]
    landed = 0
    while immortal.agents and prey.alive:
        predator.position[:] = (100.0, 100.0)
        predator.velocity[:] = 0.0
        predator.orientation = 0.0
        prey.position[:] = (103.0, 100.0)
        prey.velocity[:] = 0.0
        prey.energy = obs.MAX_ENERGY
        predator.energy = obs.MAX_ENERGY
        _, _, _, _, infos = immortal.step(
            {"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION}
        )
        landed += int(infos["predator_0"]["damage_dealt"] > 0.0)
    assert landed > 1, "the predator never got a second swing in"
    assert prey.alive is True, "the prey died despite out-healing every strike"
    assert immortal.world.step == immortal.max_cycles


def test_metabolic_rates_are_set_against_a_twenty_second_episode() -> None:
    """An agent that never eats dies well inside the 200 step horizon.

    200 decision steps at 10 Hz is **20 seconds of simulated time**, and that is
    the clock every rate has to be read against rather than intuition about
    minutes. At the retired 1.0/s a Predator lost 20 of its 100 energy over a
    whole episode and starvation was unreachable; the control below is exactly
    that arena and survives to truncation, which is what makes the assertions
    above it capable of failing.

    Measured on this arena: resting death at step 187 of 200, moving death at
    139 (69.5%) and sprinting death at 108, against a 70-80% target for the
    moving case.
    """
    horizon = 200
    resting = _still_arena()
    _hold_until_the_end(resting, REST_ACTION)
    resting_death = resting.world.step

    moving = _still_arena()
    _hold_until_the_end(moving, CRUISE_ACTION)
    moving_death = moving.world.step

    assert moving_death < resting_death < horizon
    assert 0.55 <= moving_death / horizon <= 0.85, moving_death

    control = _still_arena(NO_METABOLISM)
    _hold_until_the_end(control, CRUISE_ACTION)
    assert control.world.step == horizon
    for agent_id in control.possible_agents:
        agent = control.world.agents[agent_id]
        assert agent.alive is True
        assert agent.energy == pytest.approx(obs.MAX_ENERGY)


def test_energy_drain_rises_with_effort_for_both_teams() -> None:
    """Resting burns least, moving more, sprinting most -- and symmetrically.

    Twenty steps is short enough that the sprinter still has stamina, so the
    sprint surcharge is actually being paid rather than silently declined by the
    ``stamina > 0`` gate.
    """
    steps = 20
    metabolism = MetabolismConfig()
    moving_rate = metabolism.base_drain + metabolism.move_drain
    expected = {
        "rest": metabolism.base_drain - metabolism.rest_regen,
        "cruise": moving_rate,
        "sprint": moving_rate + metabolism.sprint_drain,
    }
    burned: dict[str, dict[str, float]] = {}
    for label, action in (
        ("rest", REST_ACTION),
        ("cruise", CRUISE_ACTION),
        ("sprint", SPRINT_ACTION),
    ):
        environment = _still_arena()
        for _ in range(steps):
            environment.step({agent: action for agent in environment.agents})
        assert environment.world.stamina.min() > 0.0, "the sprinter ran out of stamina"
        burned[label] = {
            agent_id: obs.MAX_ENERGY - float(environment.world.agents[agent_id].energy)
            for agent_id in environment.possible_agents
        }

    for label, rate in expected.items():
        for agent_id, spent in burned[label].items():
            assert spent == pytest.approx(
                rate * steps * FRAME_SKIP * DT, abs=1e-3
            ), f"{label} {agent_id}"
    for agent_id in burned["rest"]:
        assert (
            burned["rest"][agent_id]
            < burned["cruise"][agent_id]
            < burned["sprint"][agent_id]
        ), agent_id


def test_the_only_predator_refill_path_is_a_capture() -> None:
    """A capture restores a large fraction of energy, and pays it to the killer."""
    environment = ApexMatrixEnv(
        num_predators=1, num_prey=1, num_obstacles=0, num_food=0, max_cycles=32
    )
    environment.reset(seed=SEED)
    world = environment.world
    predator = world.agents["predator_0"]
    prey = world.agents["prey_0"]
    predator.position[:] = (40.0, 40.0)
    predator.velocity[:] = 0.0
    predator.orientation = 0.0
    predator.energy = 10.0
    prey.position[:] = (43.0, 40.0)
    prey.velocity[:] = 0.0
    # One strike kills only what a strike's worth of health is left in. Two landed
    # strikes kill a healthy prey; this test is about the refill, not about the
    # number of swings, so the prey starts at half a strike and dies on the first.
    # Half rather than exactly one strike's worth because physiology runs before
    # triggers resolve, so the prey regenerates a fraction of a point first and an
    # exact match would survive on 0.3 health.
    prey.health = 0.5 * environment.metabolism.strike_damage

    metabolism = environment.metabolism
    rest_drain = (metabolism.base_drain - metabolism.rest_regen) * FRAME_SKIP * DT
    _, _, _, _, infos = environment.step(
        {
            "predator_0": np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32),
            "prey_0": REST_ACTION,
        }
    )
    assert infos["predator_0"]["captures"] == 1
    # Physiology runs before triggers resolve, so the step pays its own drain
    # first and the refill lands on top of that.
    assert predator.energy == pytest.approx(
        10.0 - rest_drain + metabolism.capture_energy, abs=1e-4
    )
    # The victim died of predation, which is not a starvation.
    assert infos["prey_0"]["captured"] is True
    assert infos["prey_0"]["starved"] is False


def test_a_capture_cannot_push_energy_past_the_maximum() -> None:
    """Eating at full energy is waste, not an overflow."""
    environment = ApexMatrixEnv(
        num_predators=1, num_prey=1, num_obstacles=0, num_food=0, max_cycles=32
    )
    environment.reset(seed=SEED)
    world = environment.world
    hunter = world.agents["predator_0"]
    hunter.position[:] = (40.0, 40.0)
    hunter.velocity[:] = 0.0
    hunter.orientation = 0.0
    world.agents["prey_0"].position[:] = (43.0, 40.0)
    world.agents["prey_0"].velocity[:] = 0.0
    world.agents["prey_0"].health = 0.5 * environment.metabolism.strike_damage

    environment.step(
        {
            "predator_0": np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32),
            "prey_0": REST_ACTION,
        }
    )
    assert hunter.energy == pytest.approx(obs.MAX_ENERGY)


def test_a_graze_cannot_push_energy_past_the_maximum() -> None:
    """The Prey mirror of the capture cap, which was the tested half of the pair.

    Drop the ``np.minimum`` in ``_resolve_grazing`` and a Prey at full energy grazes
    to 144.35, which the assertions below reject.

    Note what does **not** catch it: ``observation_space.contains``.
    ``build_observation`` clips the whole vector into ``[-1, 1]`` on the way out, so
    index 4 reads exactly 1.0 at 144.35 energy just as it does at 100. The space
    check is asserted here because it is worth knowing it holds, but it is not the
    assertion that fails -- the uncapped energy is visible only in the world array,
    so that is what is pinned. An uncapped refill saturates the sensor silently
    rather than escaping its declared bounds.
    """
    environment = ApexMatrixEnv(
        num_predators=0, num_prey=1, num_obstacles=0, num_food=1, max_cycles=32
    )
    environment.reset(seed=SEED)
    world = environment.world
    prey = world.agents["prey_0"]
    prey.position[:] = (40.0, 40.0)
    prey.velocity[:] = 0.0
    world.food_positions[0] = (41.0, 40.0)
    assert prey.energy == pytest.approx(obs.MAX_ENERGY)

    metabolism = environment.metabolism
    uncapped = (
        obs.MAX_ENERGY - _rest_drain_per_step(metabolism) + metabolism.graze_energy
    )
    assert uncapped > obs.MAX_ENERGY, "the shipped rates cannot overflow at all"

    observations, _, _, _, infos = environment.step({"prey_0": TRIGGER_ACTION})
    assert infos["prey_0"]["grazed"] is True
    assert prey.energy == pytest.approx(obs.MAX_ENERGY)
    assert float(world.energy.max()) <= obs.MAX_ENERGY

    observation = observations["prey_0"]
    assert environment.observation_space("prey_0").contains(observation)
    assert observation[4] == pytest.approx(1.0)


def test_starvation_kills_after_a_grace_period_and_not_instantly() -> None:
    """At zero energy health decays for many steps before the agent dies.

    A grace period rather than an instant kill, so a policy can associate eating
    with surviving: dying outright on the step energy reaches zero says nothing
    about which of the preceding decisions was the wrong one. Make the death
    immediate and ``grace == 1``, which the assertion below rejects.
    """
    environment = _still_arena()
    metabolism = environment.metabolism
    world = environment.world
    for agent_id in environment.possible_agents:
        world.agents[agent_id].energy = 0.0

    per_step = metabolism.starvation_health_drain * FRAME_SKIP * DT
    expected = math.ceil(obs.MAX_HEALTH / per_step)
    assert expected > 1, "the config makes starvation instant, which is the defect"

    healths: list[float] = []
    grace = 0
    infos: dict = {}
    while environment.agents:
        _, rewards, terminations, _, infos = environment.step(
            {agent_id: REST_ACTION for agent_id in environment.agents}
        )
        grace += 1
        healths.append(float(world.agents["prey_0"].health))

    assert grace == expected
    # Health fell by the configured rate every step, never in one lump.
    assert healths[0] == pytest.approx(obs.MAX_HEALTH - per_step, abs=1e-4)
    assert (np.diff(healths) < 0.0).all()
    for agent_id in environment.possible_agents:
        assert world.agents[agent_id].alive is False
        assert terminations[agent_id] is True
        assert infos[agent_id]["starved"] is True
        assert infos[agent_id]["captured"] is False
        assert infos[agent_id]["captures"] == 0
        assert rewards[agent_id] == pytest.approx(STARVATION_PENALTY)


def test_starvation_costs_half_of_being_eaten() -> None:
    """Prey must fear Predators more than hunger, or fleeing stops paying.

    The ratio is the point, not the two numbers. Set ``STARVATION_PENALTY`` equal
    to ``DEATH_PENALTY`` and the first assertion fails; the rest pin that a death
    pays only its own penalty, with no survival, grazing or herding credit
    surviving alongside it, and that predation wins if both were ever flagged.
    """
    assert STARVATION_PENALTY == pytest.approx(DEATH_PENALTY / 2.0)
    assert DEATH_PENALTY < STARVATION_PENALTY < 0.0

    world = _sensor_world()
    rewards = compute_rewards(
        world,
        {
            "predator_0": RewardEvents(starved=True, captures=1),
            "prey_0": RewardEvents(starved=True, grazed=True, evaded_strike=True),
        },
    )
    assert rewards["prey_0"] == pytest.approx(STARVATION_PENALTY)
    assert rewards["predator_0"] == pytest.approx(STARVATION_PENALTY)

    eaten = compute_rewards(
        world, {"prey_0": RewardEvents(captured=True, starved=True)}
    )
    assert eaten["prey_0"] == pytest.approx(DEATH_PENALTY)


def test_food_respawns_on_a_timer_somewhere_new() -> None:
    """A consumed node is dark for exactly the configured interval, then returns.

    12 permanently-consumed nodes cannot feed 8 Prey once Prey burn energy, so
    without this every Prey starves whatever it does. The node comes back at a
    freshly sampled obstacle-free position rather than its old one, so a larder
    cannot be memorised.
    """
    environment = ApexMatrixEnv(
        num_predators=0, num_prey=1, num_obstacles=4, num_food=1, max_cycles=200
    )
    environment.reset(seed=SEED)
    world = environment.world
    prey = world.agents["prey_0"]
    prey.position[:] = (40.0, 40.0)
    prey.velocity[:] = 0.0
    world.food_positions[0] = (41.0, 40.0)
    before = world.food_positions[0].copy()

    graze = np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)
    _, _, _, _, infos = environment.step({"prey_0": graze})
    assert infos["prey_0"]["grazed"] is True
    assert not world.food_active.any()

    interval = environment.metabolism.food_respawn_steps
    dark = []
    for _ in range(interval):
        environment.step({"prey_0": REST_ACTION})
        dark.append(bool(world.food_active[0]))
    assert dark[:-1] == [False] * (interval - 1), "the node came back early"
    assert dark[-1] is True, "the node never came back"

    after = world.food_positions[0]
    assert not np.allclose(after, before), "the node reappeared where it was eaten"
    gaps = np.linalg.norm(world.obstacle_positions - after, axis=1)
    assert (gaps > world.obstacle_radii + FOOD_CLEARANCE).all()
    assert (after > 0.0).all() and (after < environment.arena_size).all()


def test_exhausted_stamina_costs_thrust_and_turn_authority() -> None:
    """A spent agent accelerates and turns less, not merely slower at the top end.

    Before this, running stamina to zero cost an agent only its sprint ceiling,
    which is why a Predator could spend 42.3% of its steps accelerating into a
    wall for free. Delete either multiplication in ``_integrate`` and the
    exhausted agent matches the fresh one exactly, which the first two ratios
    reject.

    Both measurements command thrust, so the exhausted agent keeps *spending*
    stamina and stays pinned at zero for all three physics ticks. Commanding a
    pure turn instead lets it stop, regenerate 4/s and recover part of its
    authority mid-step, which is correct behaviour and useless for a ratio.
    Orientation change depends only on steering and turn authority, never on
    speed, so thrust does not contaminate the turn measurement.
    """
    metabolism = MetabolismConfig()
    threshold = metabolism.exhaustion_threshold * obs.MAX_STAMINA

    def one_step(stamina: float, steering: float) -> tuple[float, float]:
        """Return (speed, orientation) after one full-thrust step at ``stamina``."""
        environment = ApexMatrixEnv(
            num_predators=1, num_prey=0, num_obstacles=0, num_food=0, max_cycles=32
        )
        environment.reset(seed=SEED)
        agent = environment.world.agents["predator_0"]
        agent.position[:] = (40.0, 40.0)
        agent.velocity[:] = 0.0
        agent.orientation = 0.0
        agent.stamina = stamina
        action = np.array([1.0, steering, -1.0, -1.0], dtype=np.float32)
        environment.step({"predator_0": action})
        return float(np.hypot(*agent.velocity)), float(agent.orientation)

    fresh_speed, _ = one_step(obs.MAX_STAMINA, 0.0)
    spent_speed, _ = one_step(0.0, 0.0)
    _, fresh_turn = one_step(obs.MAX_STAMINA, 1.0)
    _, spent_turn = one_step(0.0, 1.0)

    assert spent_speed == pytest.approx(
        fresh_speed * metabolism.exhausted_thrust_scale, rel=1e-5
    )
    assert spent_turn == pytest.approx(
        fresh_turn * metabolism.exhausted_turn_scale, rel=1e-5
    )

    # The reserve is only a floor, not a tax: an agent above the threshold pays
    # nothing. One step spends 0.6 stamina, so starting just above it stays above.
    above_speed, _ = one_step(threshold + 1.0, 0.0)
    _, above_turn = one_step(threshold + 1.0, 1.0)
    assert above_speed == pytest.approx(fresh_speed, rel=1e-5)
    assert above_turn == pytest.approx(fresh_turn, rel=1e-5)


def test_exhaustion_authority_ramps_linearly_rather_than_falling_off_a_cliff() -> None:
    """Authority interpolates between the floor and full across the threshold.

    Measured on the same function the physics calls. A cliff would be learnable
    only as a discontinuity in observation index 2, so the shape is asserted, not
    just its two endpoints.
    """
    environment = ApexMatrixEnv(
        num_predators=3, num_prey=0, num_obstacles=0, num_food=0, max_cycles=32
    )
    environment.reset(seed=SEED)
    metabolism = environment.metabolism
    threshold = metabolism.exhaustion_threshold * obs.MAX_STAMINA
    environment.world.stamina[:] = (0.0, 0.5 * threshold, obs.MAX_STAMINA)

    thrust, turn = environment._exhaustion_authority()
    for authority, floor in (
        (thrust, metabolism.exhausted_thrust_scale),
        (turn, metabolism.exhausted_turn_scale),
    ):
        assert authority[0] == pytest.approx(floor)
        assert authority[1] == pytest.approx(0.5 * (1.0 + floor))
        assert authority[2] == pytest.approx(1.0)


def test_the_observation_stays_155_wide_while_an_agent_starves() -> None:
    """Metabolism moved indices 2 and 4; it did not widen the vector.

    Checked **under** the state change rather than at reset, which is where a
    fixed-width structure actually has to hold. The three physiological channels
    are given three different values, so an index swap between stamina, health
    and energy fails here rather than passing on identical defaults.

    155, not Milestone 8's 144, not Milestone 6's 136, not Milestone 3c's 120 and not
    Milestone 3b's 112: the density block carries a neighbour's health as of 3c, its
    relative motion as of Milestone 6 and its sex as of Milestone 9, and the vector ends
    in Milestone 8's identity one-hot and Milestone 9's three reproduction floats. The
    width still has to be constant *under* attrition, which is what this rollout checks
    -- the padding for a vanished neighbour is six fields wide rather than three, and
    the identity block must keep pointing at the same slot as teammates die rather than
    following a rank among the survivors.
    """
    environment = _still_arena()
    world = environment.world
    prey = world.agents["prey_0"]
    prey.stamina, prey.health, prey.energy = 42.0, 77.0, 13.0

    vector = obs.build_observation("prey_0", world)
    assert vector.shape == (OBS_DIM,)
    assert vector[2] == pytest.approx(42.0 / obs.MAX_STAMINA)
    assert vector[3] == pytest.approx(77.0 / obs.MAX_HEALTH)
    assert vector[4] == pytest.approx(13.0 / obs.MAX_ENERGY)

    observations: dict = {}
    starving = 0
    while environment.agents:
        observations, _, _, _, _ = environment.step(
            {agent_id: REST_ACTION for agent_id in environment.agents}
        )
        for agent_id, observation in observations.items():
            assert observation.shape == (OBS_DIM,)
            assert environment.observation_space(agent_id).contains(observation)
            row = world.agent_index[agent_id]
            assert observation[2] == pytest.approx(
                world.stamina[row] / obs.MAX_STAMINA, abs=1e-6
            )
            assert observation[4] == pytest.approx(
                world.energy[row] / obs.MAX_ENERGY, abs=1e-6
            )
            if world.energy[row] == 0.0 and world.health[row] < obs.MAX_HEALTH:
                starving += 1
    assert starving > 0, "nothing ever starved, so the width was never stressed"
    assert OBS_DIM == 155


# --- Milestone 3a: every metabolic rate is read, not merely handed over -------
#
# ``test_the_metabolism_section_reaches_the_arena`` proves the config object was
# *passed* to the environment. It cannot prove that any field is *read*: its
# assertion compares a frozen dataclass to itself, and 9 of these 11 rates could
# be replaced by literals inside ``core_env.py`` with the whole suite green.
#
# Predicting a default-configured arena from ``MetabolismConfig()`` does not close
# that hole either -- which is what the drain tests above do -- because a literal
# equal to the default cancels on both sides of the comparison. So each rate is
# given a value it does **not** have by default, and the arena's measured
# behaviour is checked against a prediction derived from the config that built it.

# Steps held in the effort measurements; short enough that a sprinter still has
# stamina, so the sprint surcharge is paid rather than declined.
EFFORT_STEPS = 10
# Energy an agent is dropped to before it eats, so a capped refill is visible as a
# number rather than as a clamp.
START_ENERGY = 10.0
# Stamina at which the exhaustion ramp is sampled: inside the default threshold
# band (0.2 * 100) and inside the variant's (0.5 * 100), so both readings are
# interpolated rather than pinned to an endpoint.
PARTIAL_STAMINA = 10.0
TRIGGER_ACTION = np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)
# Health a wounded agent is dropped to before its recovery is measured, and the
# steps it is then left alone for. Low enough that the regeneration cap at
# MAX_HEALTH is nowhere near, so what is measured is the rate.
WOUNDED_HEALTH = 20.0
REGEN_STEPS = 10


def _rest_drain_per_step(metabolism: MetabolismConfig) -> float:
    """Return the energy a resting agent loses in one decision step."""
    return (metabolism.base_drain - metabolism.rest_regen) * FRAME_SKIP * DT


def _energy_spent(metabolism: MetabolismConfig, action: np.ndarray) -> float:
    """Return the energy a Prey burns holding ``action`` for ``EFFORT_STEPS``."""
    environment = _still_arena(metabolism)
    for _ in range(EFFORT_STEPS):
        environment.step({agent: action for agent in environment.agents})
    assert environment.world.stamina.min() > 0.0, "the sprinter ran out of stamina"
    return obs.MAX_ENERGY - float(environment.world.agents["prey_0"].energy)


def _energy_after_a_capture(metabolism: MetabolismConfig) -> float:
    """Return a Predator's energy one step after it strikes from ``START_ENERGY``."""
    environment = ApexMatrixEnv(
        num_predators=1,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=32,
        metabolism=metabolism,
    )
    environment.reset(seed=SEED)
    predator = environment.world.agents["predator_0"]
    prey = environment.world.agents["prey_0"]
    predator.position[:] = (40.0, 40.0)
    predator.velocity[:] = 0.0
    predator.orientation = 0.0
    predator.energy = START_ENERGY
    prey.position[:] = (43.0, 40.0)
    prey.velocity[:] = 0.0
    # Half a strike's health, so the kill lands on the first swing: this measures
    # capture_energy, not how many strikes a kill takes.
    prey.health = 0.5 * metabolism.strike_damage
    _, _, _, _, infos = environment.step(
        {"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION}
    )
    assert infos["predator_0"]["captures"] == 1
    assert infos["predator_0"]["capture_credit"] == pytest.approx(1.0)
    return float(predator.energy)


def _energy_after_a_graze(metabolism: MetabolismConfig) -> float:
    """Return a Prey's energy one step after it grazes from ``START_ENERGY``."""
    environment = ApexMatrixEnv(
        num_predators=0,
        num_prey=1,
        num_obstacles=0,
        num_food=1,
        max_cycles=32,
        metabolism=metabolism,
    )
    environment.reset(seed=SEED)
    prey = environment.world.agents["prey_0"]
    prey.position[:] = (40.0, 40.0)
    prey.velocity[:] = 0.0
    prey.energy = START_ENERGY
    environment.world.food_positions[0] = (41.0, 40.0)
    _, _, _, _, infos = environment.step({"prey_0": TRIGGER_ACTION})
    assert infos["prey_0"]["grazed"] is True
    return float(prey.energy)


def _refill_prediction(metabolism: MetabolismConfig, gained: float) -> float:
    """Return the energy a refill should land on, drain paid first and capped."""
    return min(obs.MAX_ENERGY, START_ENERGY - _rest_drain_per_step(metabolism) + gained)


def _health_after_one_starving_step(metabolism: MetabolismConfig) -> float:
    """Return a Prey's health after one decision step held at zero energy."""
    environment = _still_arena(metabolism)
    for agent_id in environment.possible_agents:
        environment.world.agents[agent_id].energy = 0.0
    environment.step({agent: REST_ACTION for agent in environment.agents})
    return float(environment.world.agents["prey_0"].health)


def _lone_predator(metabolism: MetabolismConfig) -> ApexMatrixEnv:
    """Return a reset one-Predator arena with nothing else in it."""
    environment = ApexMatrixEnv(
        num_predators=1,
        num_prey=0,
        num_obstacles=0,
        num_food=0,
        max_cycles=32,
        metabolism=metabolism,
    )
    environment.reset(seed=SEED)
    return environment


def _thrust_authority_at(metabolism: MetabolismConfig, stamina: float) -> float:
    """Return the thrust authority the physics would apply at ``stamina``.

    Read off ``_exhaustion_authority`` itself, which is the function
    :meth:`ApexMatrixEnv._integrate` multiplies the commanded thrust by.
    """
    environment = _lone_predator(metabolism)
    environment.world.stamina[:] = stamina
    return float(environment._exhaustion_authority()[0][0])


def _authority_prediction(
    metabolism: MetabolismConfig, stamina: float, floor: float
) -> float:
    """Return the authority the ramp should produce at ``stamina``."""
    threshold = metabolism.exhaustion_threshold * obs.MAX_STAMINA
    return floor + (1.0 - floor) * min(stamina / threshold, 1.0)


def _one_thrust_step(
    metabolism: MetabolismConfig, stamina: float, steering: float
) -> tuple[float, float]:
    """Return (speed, orientation) after one full-thrust step at ``stamina``.

    Thrust is commanded in both cases, so a spent agent keeps spending and stays
    pinned at zero stamina for all three physics ticks instead of regenerating
    part of its authority back mid-step.
    """
    environment = _lone_predator(metabolism)
    agent = environment.world.agents["predator_0"]
    agent.position[:] = (40.0, 40.0)
    agent.velocity[:] = 0.0
    agent.orientation = 0.0
    agent.stamina = stamina
    action = np.array([1.0, steering, -1.0, -1.0], dtype=np.float32)
    environment.step({"predator_0": action})
    return float(np.hypot(*agent.velocity)), float(agent.orientation)


def _spent_speed_ratio(metabolism: MetabolismConfig) -> float:
    """Return a zero-stamina agent's speed as a fraction of a fresh agent's.

    Velocity is linear in commanded thrust here -- one step, no speed cap reached
    -- so the ratio is the thrust authority at zero stamina and nothing else.
    """
    spent, _ = _one_thrust_step(metabolism, 0.0, 0.0)
    fresh, _ = _one_thrust_step(metabolism, obs.MAX_STAMINA, 0.0)
    return spent / fresh


def _spent_turn_ratio(metabolism: MetabolismConfig) -> float:
    """Return a zero-stamina agent's turn as a fraction of a fresh agent's."""
    _, spent = _one_thrust_step(metabolism, 0.0, 1.0)
    _, fresh = _one_thrust_step(metabolism, obs.MAX_STAMINA, 1.0)
    return spent / fresh


def _duel(metabolism: MetabolismConfig) -> ApexMatrixEnv:
    """Return a reset 1v1 arena with the Prey parked inside the Predator's arc."""
    environment = ApexMatrixEnv(
        num_predators=1,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=200,
        metabolism=metabolism,
    )
    environment.reset(seed=SEED)
    predator = environment.world.agents["predator_0"]
    prey = environment.world.agents["prey_0"]
    predator.position[:] = (100.0, 100.0)
    predator.velocity[:] = 0.0
    predator.orientation = 0.0
    prey.position[:] = (103.0, 100.0)
    prey.velocity[:] = 0.0
    return environment


def _health_after_one_strike(metabolism: MetabolismConfig) -> float:
    """Return a Prey's health one decision step after one landed strike.

    Regeneration cannot contaminate this: the Prey starts at ``MAX_HEALTH``, which
    the ``np.minimum`` in the regeneration path clamps to, so the only thing that
    moves health on this step is the strike.
    """
    environment = _duel(metabolism)
    prey = environment.world.agents["prey_0"]
    _, _, _, _, infos = environment.step(
        {"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION}
    )
    assert infos["predator_0"]["damage_dealt"] > 0.0, "the strike never landed"
    return float(prey.health)


def _health_regained(metabolism: MetabolismConfig) -> float:
    """Return the health a wounded, unmolested Prey recovers over REGEN_STEPS.

    Nothing has ever struck this Prey -- ``steps_since_struck`` starts at its
    never-hit sentinel -- so the regeneration delay is already satisfied and this
    isolates the rate from the delay.
    """
    environment = _still_arena(metabolism)
    prey = environment.world.agents["prey_0"]
    prey.health = WOUNDED_HEALTH
    for _ in range(REGEN_STEPS):
        environment.step({agent: REST_ACTION for agent in environment.agents})
    return float(prey.health) - WOUNDED_HEALTH


def _steps_until_healing_resumes(metabolism: MetabolismConfig) -> float:
    """Return the decision steps after a landed strike before health rises again.

    One more than ``health_regen_delay``, and the extra step is the step ordering
    rather than an off-by-one: ``_advance_timers`` runs *before*
    ``_resolve_triggers``, so the strike sets ``steps_since_struck`` to zero after
    that step's increment, and the counter first reaches the delay on the step after
    ``delay`` further ones.
    """
    environment = _duel(metabolism)
    prey = environment.world.agents["prey_0"]
    environment.step({"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION})
    wounded = float(prey.health)
    assert wounded < obs.MAX_HEALTH, "the strike never landed"
    waited = 0
    while environment.agents and float(prey.health) <= wounded:
        environment.step({agent: REST_ACTION for agent in environment.agents})
        waited += 1
    assert float(prey.health) > wounded, "health never recovered at all"
    return float(waited)


def _wounded_speed_ratio(metabolism: MetabolismConfig) -> float:
    """Return a half-health agent's speed as a fraction of a healthy one's.

    Velocity is linear in commanded thrust over one step and the cap is nowhere
    near, so the ratio is the wound factor and nothing else -- the same argument
    ``_spent_speed_ratio`` makes for the stamina floor. Regeneration is switched off
    by marking the agent as just struck, and the health it acted at is asserted
    afterwards rather than assumed.
    """

    def one_step(health: float) -> float:
        environment = _lone_predator(metabolism)
        world = environment.world
        agent = world.agents["predator_0"]
        agent.position[:] = (40.0, 40.0)
        agent.velocity[:] = 0.0
        agent.orientation = 0.0
        agent.health = health
        world.steps_since_struck[:] = 0
        environment.step(
            {"predator_0": np.array([1.0, 0.0, -1.0, -1.0], dtype=np.float32)}
        )
        assert agent.health == pytest.approx(health), "health moved mid-measurement"
        return float(np.hypot(*agent.velocity))

    return one_step(0.5 * obs.MAX_HEALTH) / one_step(obs.MAX_HEALTH)


def _dark_steps(metabolism: MetabolismConfig) -> float:
    """Return how many decision steps a consumed food node stays dark."""
    environment = ApexMatrixEnv(
        num_predators=0,
        num_prey=1,
        num_obstacles=0,
        num_food=1,
        max_cycles=200,
        metabolism=metabolism,
    )
    environment.reset(seed=SEED)
    world = environment.world
    prey = world.agents["prey_0"]
    prey.position[:] = (40.0, 40.0)
    prey.velocity[:] = 0.0
    world.food_positions[0] = (41.0, 40.0)
    _, _, _, _, infos = environment.step({"prey_0": TRIGGER_ACTION})
    assert infos["prey_0"]["grazed"] is True
    dark = 0
    while not bool(world.food_active[0]) and environment.agents:
        environment.step({"prey_0": REST_ACTION})
        dark += 1
    assert bool(world.food_active[0]), "the node never came back"
    return float(dark)


def _energy_after_a_swing(metabolism: MetabolismConfig) -> float:
    """Return a lone Predator's energy one step after it swings at nothing.

    Deliberately a **miss**: the arena holds no Prey at all, so what this reads
    is the price of the attempt and it cannot pick up ``capture_energy``. Move
    the charge into :meth:`ApexMatrixEnv._apply_damage` -- pay for hits, which is
    the one variant that would reward the behaviour Milestone 3d exists to
    measure -- and this returns the baseline while its prediction follows the
    config.
    """
    environment = _lone_predator(metabolism)
    predator = environment.world.agents["predator_0"]
    predator.velocity[:] = 0.0
    _, _, _, _, infos = environment.step({"predator_0": TRIGGER_ACTION})
    assert infos["predator_0"]["damage_dealt"] == 0.0, "there was something to hit"
    assert (
        int(predator.cooldown) == obs.STRIKE_COOLDOWN_STEPS
    ), "the swing never resolved, so nothing was charged for"
    return float(predator.energy)


class MetabolicEffect(NamedTuple):
    """One rate, a value it does not hold by default, and how to see the change.

    ``measure`` reads a number out of a live arena; ``predict`` derives the same
    number from the config that arena was built with. The two come from opposite
    directions on purpose: a use site replaced by a literal moves ``measure`` and
    leaves ``predict`` where it was.
    """

    field: str
    variant: float
    measure: Callable[[MetabolismConfig], float]
    predict: Callable[[MetabolismConfig], float]


METABOLIC_EFFECTS = (
    MetabolicEffect(
        "base_drain",
        20.0,
        lambda m: _energy_spent(m, REST_ACTION),
        lambda m: _rest_drain_per_step(m) * EFFORT_STEPS,
    ),
    MetabolicEffect(
        "rest_regen",
        6.0,
        lambda m: _energy_spent(m, REST_ACTION),
        lambda m: _rest_drain_per_step(m) * EFFORT_STEPS,
    ),
    MetabolicEffect(
        "move_drain",
        9.0,
        lambda m: _energy_spent(m, CRUISE_ACTION),
        lambda m: (m.base_drain + m.move_drain) * EFFORT_STEPS * FRAME_SKIP * DT,
    ),
    MetabolicEffect(
        "sprint_drain",
        16.0,
        lambda m: _energy_spent(m, SPRINT_ACTION),
        lambda m: (m.base_drain + m.move_drain + m.sprint_drain)
        * EFFORT_STEPS
        * FRAME_SKIP
        * DT,
    ),
    MetabolicEffect(
        "capture_energy",
        25.0,
        _energy_after_a_capture,
        lambda m: _refill_prediction(m, m.capture_energy),
    ),
    MetabolicEffect(
        "graze_energy",
        12.0,
        _energy_after_a_graze,
        lambda m: _refill_prediction(m, m.graze_energy),
    ),
    MetabolicEffect(
        "starvation_health_drain",
        12.5,
        _health_after_one_starving_step,
        lambda m: obs.MAX_HEALTH - m.starvation_health_drain * FRAME_SKIP * DT,
    ),
    MetabolicEffect(
        "exhaustion_threshold",
        0.5,
        lambda m: _thrust_authority_at(m, PARTIAL_STAMINA),
        lambda m: _authority_prediction(m, PARTIAL_STAMINA, m.exhausted_thrust_scale),
    ),
    MetabolicEffect(
        "exhausted_thrust_scale",
        0.9,
        _spent_speed_ratio,
        lambda m: m.exhausted_thrust_scale,
    ),
    MetabolicEffect(
        "exhausted_turn_scale",
        0.1,
        _spent_turn_ratio,
        lambda m: m.exhausted_turn_scale,
    ),
    MetabolicEffect(
        "food_respawn_steps",
        3,
        _dark_steps,
        lambda m: float(m.food_respawn_steps),
    ),
    MetabolicEffect(
        "strike_damage",
        30.0,
        _health_after_one_strike,
        lambda m: obs.MAX_HEALTH - m.strike_damage,
    ),
    MetabolicEffect(
        "health_regen",
        9.0,
        _health_regained,
        lambda m: m.health_regen * REGEN_STEPS * FRAME_SKIP * DT,
    ),
    MetabolicEffect(
        "health_regen_delay",
        3,
        _steps_until_healing_resumes,
        # One more than the delay; see _steps_until_healing_resumes for why the
        # extra step is the step ordering rather than an off-by-one.
        lambda m: float(m.health_regen_delay + 1),
    ),
    MetabolicEffect(
        "wounded_speed_floor",
        0.8,
        _wounded_speed_ratio,
        lambda m: m.wounded_speed_floor + (1.0 - m.wounded_speed_floor) * 0.5,
    ),
    MetabolicEffect(
        "strike_energy_cost",
        4.0,
        _energy_after_a_swing,
        lambda m: obs.MAX_ENERGY - _rest_drain_per_step(m) - m.strike_energy_cost,
    ),
)


@pytest.mark.parametrize(
    "effect", METABOLIC_EFFECTS, ids=[effect.field for effect in METABOLIC_EFFECTS]
)
def test_each_metabolic_rate_changes_what_the_arena_does(
    effect: MetabolicEffect,
) -> None:
    """Two arenas differing in one rate behave measurably differently.

    The effect test, not the plumbing test. Replace this rate's use site in
    ``core_env.py`` with its default value as a literal and the variant arena stops
    moving: the measurement returns the baseline's number while the prediction
    follows the config, so both the exact assertion and the "differs" assertion
    fail. That is the check ``trainer.env.metabolism == config.metabolism`` cannot
    make -- a frozen dataclass compares equal to itself no matter what the arena
    does with it.
    """
    baseline = MetabolismConfig()
    variant = replace(baseline, **{effect.field: effect.variant})
    assert getattr(variant, effect.field) != getattr(baseline, effect.field)

    measured_baseline = effect.measure(baseline)
    measured_variant = effect.measure(variant)
    assert measured_baseline == pytest.approx(
        effect.predict(baseline), rel=1e-4, abs=1e-3
    ), f"{effect.field}: baseline arena"
    assert measured_variant == pytest.approx(
        effect.predict(variant), rel=1e-4, abs=1e-3
    ), f"{effect.field}: variant arena"
    assert measured_variant != pytest.approx(
        measured_baseline, rel=1e-3
    ), f"{effect.field}: the rate changed nothing"


def test_the_effect_sweep_covers_every_metabolic_rate() -> None:
    """A rate added to ``MetabolismConfig`` without an effect test fails here.

    The sweep above is only as good as its coverage, and coverage of a dataclass is
    checkable rather than reviewable.
    """
    covered = [effect.field for effect in METABOLIC_EFFECTS]
    declared = [entry.name for entry in fields(MetabolismConfig)]
    assert sorted(covered) == sorted(declared)
    assert len(covered) == len(set(covered)) == len(declared) == 16


# --- Milestone 3a: the prey herd reward --------------------------------------


def _herd_world(threat_at: tuple[float, float]) -> WorldState:
    """Return one Predator and four Prey, three of them clustered together.

    ``prey_0`` sits at the centre with two allies close by and a third far away,
    so the bonus has a value strictly between its extremes, and the Predator is
    placed by the caller to switch the threat gate on or off.
    """
    return WorldState(
        agent_ids=["predator_0", "prey_0", "prey_1", "prey_2", "prey_3"],
        teams=[obs.PREDATOR, obs.PREY, obs.PREY, obs.PREY, obs.PREY],
        positions=np.array(
            [
                threat_at,
                [100.0, 100.0],
                [105.0, 100.0],
                [100.0, 110.0],
                [180.0, 180.0],
            ],
            dtype=np.float32,
        ),
        orientations=np.zeros(5, dtype=np.float32),
        obstacle_positions=np.zeros((0, 2), dtype=np.float32),
        obstacle_radii=np.zeros(0, dtype=np.float32),
        food_positions=np.zeros((0, 2), dtype=np.float32),
        food_active=np.zeros(0, dtype=bool),
    )


def test_the_herd_bonus_pays_only_while_a_predator_is_in_threat_range() -> None:
    """Grouping pays when there is something to group against, and not otherwise.

    Unconditional grouping must not pay, or Prey huddle in a corner and ignore
    the food they now need to survive. Drop the gate and the first assertion
    fails; the value it takes once the gate opens is checked by hand below it, so
    a gate that opens but pays nothing fails too.
    """
    safe = _herd_world((100.0, 100.0 + HERD_THREAT_RADIUS + 5.0))
    assert herd_proximity_bonus(safe.agents["prey_0"], safe) == pytest.approx(0.0)

    hunted = _herd_world((100.0, 100.0 + HERD_THREAT_RADIUS - 5.0))
    bonus = herd_proximity_bonus(hunted.agents["prey_0"], hunted)
    # Two allies at 5m and 10m of a 25m radius; the fourth prey is 113m away and
    # contributes nothing. Divided by the full roster of 4 minus self.
    expected = ((1.0 - 5.0 / HERD_RADIUS) + (1.0 - 10.0 / HERD_RADIUS)) / 3.0
    assert bonus == pytest.approx(expected, abs=1e-6)
    assert 0.0 < bonus < 1.0


def test_the_herd_bonus_needs_allies_as_well_as_a_threat() -> None:
    """A lone prey under threat earns nothing; scattering costs the whole bonus."""
    world = _herd_world((100.0, 100.0 + HERD_THREAT_RADIUS - 5.0))
    prey = world.agents["prey_0"]
    for ally in ("prey_1", "prey_2", "prey_3"):
        world.agents[ally].alive = False
    assert herd_proximity_bonus(prey, world) == pytest.approx(0.0)

    # Alive but all beyond the herd radius: the term is about being together, not
    # about being alive.
    for index, ally in enumerate(("prey_1", "prey_2", "prey_3")):
        world.agents[ally].alive = True
        away = 100.0 + HERD_RADIUS + 5.0 * (index + 1)
        world.agents[ally].position[:] = (away, 100.0)
    assert herd_proximity_bonus(prey, world) == pytest.approx(0.0)


def test_predators_earn_no_herd_bonus_and_prey_earn_no_pack_bonus() -> None:
    """The two coordination terms stay on their own teams."""
    world = _herd_world((100.0, 105.0))
    assert herd_proximity_bonus(world.agents["predator_0"], world) == 0.0
    assert pack_proximity_bonus(world.agents["prey_0"], world) == 0.0

    herd = herd_proximity_bonuses(world)
    pack = pack_proximity_bonuses(world)
    predator_row = world.agent_index["predator_0"]
    assert herd[predator_row] == 0.0
    for row in world.team_rows(obs.PREY, alive_only=False):
        assert pack[row] == 0.0


def test_the_herd_radii_are_pinned_to_absolute_metres() -> None:
    """``HERD_RADIUS`` and ``HERD_THREAT_RADIUS`` are numbers, not free parameters.

    ``PACK_RADIUS`` is pinned by an absolute assertion; these two were not. Every
    other herd expectation in this file derives its expected value *from* the
    constant, so the constant cancels on both sides of the comparison and
    ``HERD_RADIUS = 60`` survives the whole suite. The absolute bonus value below
    closes the other half: a radius that changed the behaviour without changing the
    named constant would fail it.
    """
    assert HERD_RADIUS == 25.0
    assert HERD_THREAT_RADIUS == 30.0
    # The herd radius mirrors the pack radius by design, and the threat gate reaches
    # further, so grouping is paid for before contact rather than at it.
    assert HERD_RADIUS == PACK_RADIUS
    assert HERD_THREAT_RADIUS > HERD_RADIUS

    # Threat 25m away, allies at exactly 5m and 10m, fourth prey 113m away.
    world = _herd_world((100.0, 125.0))
    assert herd_proximity_bonus(world.agents["prey_0"], world) == pytest.approx(
        (0.8 + 0.6) / 3.0, abs=1e-6
    )


def test_the_herd_divisor_is_the_full_roster_and_never_the_survivors() -> None:
    """Allies dying must not inflate the herd bonus of whoever is left.

    ``_herd_normalizer`` divides by the **full** prey roster minus one. Switch its
    ``alive_only=False`` to ``True`` and the whole suite still passes: every other
    herd expectation is derived from ``_herd_normalizer`` itself, and the
    batched/reference parity test cannot see it because both sides call the same
    function -- the parity test shares the bug.

    It matters in this regime rather than in principle. 6.5 of 8 prey die in a
    default run, so with two left an ally at 5 m would pay 0.8 instead of 0.267: a
    3x inflation of a term worth roughly 60% of prey return, arriving exactly when
    the herd it is paying for has stopped existing. The numbers below are absolute,
    so the mutation fails them.
    """
    world = _herd_world((100.0, 100.0 + HERD_THREAT_RADIUS - 5.0))
    roster = int(world.team_rows(obs.PREY, alive_only=False).size)
    assert roster == 4
    assert _herd_normalizer(world) == 3.0

    for casualty in ("prey_2", "prey_3"):
        world.agents[casualty].alive = False
    assert int(world.team_rows(obs.PREY).size) == 2
    # Unchanged by the deaths: the divisor is a property of the roster.
    assert _herd_normalizer(world) == 3.0

    # prey_1 is the only surviving ally, 5m away in a 25m radius.
    closeness = 1.0 - 5.0 / HERD_RADIUS
    assert closeness == pytest.approx(0.8)
    expected = closeness / 3.0
    assert herd_proximity_bonus(world.agents["prey_0"], world) == pytest.approx(
        expected, abs=1e-6
    )
    batched = herd_proximity_bonuses(world)
    assert batched[world.agent_index["prey_0"]] == pytest.approx(expected, abs=1e-6)
    # An alive-only divisor would be 1, i.e. the raw closeness, 3x larger.
    assert expected == pytest.approx(closeness / 3.0)
    assert expected != pytest.approx(closeness, rel=1e-3)


def test_the_herd_divisor_holds_while_prey_are_being_eaten() -> None:
    """Measured across a live episode whose prey roster actually drains.

    The static case above pins the arithmetic; this pins that the divisor does not
    drift as prey die, which is the failure mode. An alive-only divisor rises
    monotonically as the roster empties, so the term would grow at exactly the
    moment there is no herd left to reward.
    """
    environment = ApexMatrixEnv(
        num_predators=4, num_prey=8, max_cycles=200, arena_size=80.0
    )
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    world = environment.world
    roster = int(world.team_rows(obs.PREY, alive_only=False).size)
    alive_counts = set()
    while environment.agents:
        environment.step(random_actions(environment, rng))
        alive_counts.add(int(world.team_rows(obs.PREY).size))
        assert _herd_normalizer(world) == float(roster - 1)
    assert min(alive_counts) < roster, "no prey died, so nothing was exercised"


def test_batched_herd_proximity_matches_the_reference_implementation() -> None:
    """The whole-herd pass agrees with the per-prey builder on a live rollout."""
    environment = ApexMatrixEnv(
        num_predators=5, num_prey=9, max_cycles=1000, identity=NO_IDENTITY
    )
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    for _ in range(12):
        if not environment.agents:
            break
        environment.step(random_actions(environment, rng))

    world = environment.world
    batched = herd_proximity_bonuses(world)
    checked = 0
    for agent_id in world.agent_ids:
        agent = world.agents[agent_id]
        if not agent.alive:
            continue
        reference = herd_proximity_bonus(agent, world)
        assert batched[world.agent_index[agent_id]] == pytest.approx(
            reference, abs=1e-6
        )
        checked += 1
    assert checked > 0


def test_both_proximity_coefficients_are_zero_and_the_functions_are_not() -> None:
    """Milestone 3b prices both coordination terms at nothing, as a control.

    This replaces ``test_the_herd_bonus_is_large_enough_to_change_behaviour``, whose
    premise -- that the herd term had to be worth more than the survival tick --
    stopped being the design. Measured over 30 held-out layouts, the term paid 51.4%
    of net prey return trained against **51.5% for a uniform random policy on the
    same layouts**, and the predator mirror paid 72.8% of net predator return. A
    share a random control reproduces is not a property of the policy, and a term
    that large would confound the damage experiment whatever it meant. So the price
    is zero: if packs appear while proximity pays nothing, the damage mechanic
    caused it.

    **A control has to be distinguishable from a deletion**, which is what the
    second half checks. The bonus functions still compute the same non-zero
    quantities, so re-pricing either term is one number and every test of the
    geometry still means something; only the payout is gone. Set either coefficient
    back to a non-zero value and the paid-nothing assertions fail; delete the
    functions or their gating and the non-zero assertions fail.
    """
    assert PACK_PROXIMITY_COEF == 0.0
    assert HERD_PROXIMITY_COEF == 0.0

    # A tightly grouped, threatened prey earns exactly its survival tick and not a
    # fraction more.
    world = _herd_world((100.0, 100.0 + HERD_THREAT_RADIUS - 5.0))
    rewards = compute_rewards(world, {"prey_0": RewardEvents()})
    assert rewards["prey_0"] == pytest.approx(PREY_SURVIVAL_REWARD)

    # And the mechanism it is not being paid for is alive and measuring something:
    # this prey is genuinely herding, by the same function compute_rewards calls.
    herd = herd_proximity_bonuses(world)[world.agent_index["prey_0"]]
    assert herd > 0.0
    assert herd == pytest.approx(
        herd_proximity_bonus(world.agents["prey_0"], world), abs=1e-9
    )

    # The predator side, likewise: an encircling pack still scores a positive
    # encirclement bonus and is still paid nothing for it.
    pack_world = _sensor_world()
    pack_world.agents["prey_0"].position[:] = (110.0, 100.0)
    pack_world.agents["predator_1"].position[:] = (105.0, 105.0)
    pack = pack_proximity_bonuses(pack_world)[pack_world.agent_index["predator_0"]]
    assert pack > 0.0
    paid = compute_rewards(pack_world, {"predator_0": RewardEvents()})["predator_0"]
    assert paid == pytest.approx(PREDATOR_ENERGY_DECAY)


def test_a_zero_priced_proximity_term_is_not_computed_at_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A coefficient of zero skips the term, and a non-zero one restores it.

    Milestone 3b left both bonus matrices being built every step and multiplied by
    0.0: measured at the 96 agent roster, 111.0 us of the 143.5 us
    ``compute_rewards`` spent per step -- **74.5% of the function**, and essentially
    the whole 6.7% throughput regression 3b introduced -- to produce zeros.

    B4's requirement is that the constants, the functions and their tests survive, not
    that they be called per step for nothing. Both halves are checked here: with the
    coefficient at zero the bonus function is never entered, and with it re-priced the
    same function is entered and its value is paid. Remove the short-circuit and the
    first half fails; short-circuit unconditionally and the second half does.
    """
    world = _herd_world((100.0, 100.0 + HERD_THREAT_RADIUS - 5.0))
    pack_world = _sensor_world()
    pack_world.agents["prey_0"].position[:] = (110.0, 100.0)
    pack_world.agents["predator_1"].position[:] = (105.0, 105.0)

    def refuse(_: WorldState) -> None:
        raise AssertionError("a proximity term priced at zero was computed anyway")

    monkeypatch.setattr(rewards_module, "herd_proximity_bonuses", refuse)
    monkeypatch.setattr(rewards_module, "pack_proximity_bonuses", refuse)
    assert PACK_PROXIMITY_COEF == 0.0
    assert HERD_PROXIMITY_COEF == 0.0
    # Both teams, and the rewards are exactly what they were with the terms computed.
    assert compute_rewards(world, {"prey_0": RewardEvents()})[
        "prey_0"
    ] == pytest.approx(PREY_SURVIVAL_REWARD)
    assert compute_rewards(pack_world, {"predator_0": RewardEvents()})[
        "predator_0"
    ] == pytest.approx(PREDATOR_ENERGY_DECAY)

    # Re-priced, the same function is called again and its value is paid. This is the
    # half that fails if the skip is made unconditional.
    calls: list[str] = []
    real_herd = herd_proximity_bonuses

    def counted(state: WorldState) -> np.ndarray:
        calls.append("herd")
        return real_herd(state)

    monkeypatch.setattr(rewards_module, "herd_proximity_bonuses", counted)
    monkeypatch.setattr(rewards_module, "HERD_PROXIMITY_COEF", 0.5)
    paid = compute_rewards(world, {"prey_0": RewardEvents()})["prey_0"]
    assert calls == ["herd"]
    bonus = real_herd(world)[world.agent_index["prey_0"]]
    assert bonus > 0.0
    assert paid == pytest.approx(PREY_SURVIVAL_REWARD + 0.5 * bonus)


def test_surviving_with_a_full_belly_beats_surviving_on_empty() -> None:
    """Stored energy pays out at truncation, for both teams, and only to survivors.

    B3, and the staged precursor to reproduction. Without it, an agent that ends the
    episode starving scores exactly as well as one that ends it fed, so there is no
    reason to eat past bare survival -- and reproduction would have arrived to answer
    a question nobody had asked. Drop the term from either reward function and the
    full/empty comparison for that team fails; pay it to the dead as well and the
    death assertions fail.

    The payout is deliberately small against the events that matter: a full belly is
    worth less than one capture and more than one graze.
    """
    world = _sensor_world()
    full = compute_rewards(
        world,
        {
            "predator_0": RewardEvents(final_energy=obs.MAX_ENERGY),
            "prey_0": RewardEvents(final_energy=obs.MAX_ENERGY),
        },
    )
    empty = compute_rewards(
        world, {"predator_0": RewardEvents(), "prey_0": RewardEvents()}
    )
    banked = SURVIVAL_ENERGY_COEF * obs.MAX_ENERGY
    for agent_id in ("predator_0", "prey_0"):
        assert full[agent_id] - empty[agent_id] == pytest.approx(banked), agent_id
        assert full[agent_id] > empty[agent_id], agent_id
    assert GRAZING_REWARD < banked < CAPTURE_REWARD

    # Death pays only its own penalty. A corpse's energy buys nothing.
    dead = compute_rewards(
        world,
        {
            "predator_0": RewardEvents(starved=True, final_energy=obs.MAX_ENERGY),
            "prey_0": RewardEvents(captured=True, final_energy=obs.MAX_ENERGY),
        },
    )
    assert dead["predator_0"] == pytest.approx(STARVATION_PENALTY)
    assert dead["prey_0"] == pytest.approx(DEATH_PENALTY)


def test_final_energy_is_reported_only_for_agents_that_survived_truncation() -> None:
    """``infos["final_energy"]`` is the survivor payout basis, and zero for the dead.

    The reward functions already discard ``final_energy`` on a death branch, so paying
    it to the dead changes no reward today and no reward-level assertion can see it.
    What can see it is the info dict, which is a published contract: the trainer, the
    behaviour probe and ``scripts/reward_decomposition.py`` all read it, and the
    reproduction milestone is specifically going to convert stored energy into
    offspring. A prey eaten on the truncation step still holds most
    of a full stomach, so reporting it would be a live untruth rather than a harmless
    zero. Remove the liveness check in ``_pay_out_stored_energy`` and this fails; it
    was found by removing it and watching everything else pass.
    """
    environment = ApexMatrixEnv(
        num_predators=1, num_prey=2, num_obstacles=0, num_food=0, max_cycles=1
    )
    environment.reset(seed=SEED)
    world = environment.world
    predator = world.agents["predator_0"]
    predator.position[:] = (100.0, 100.0)
    predator.velocity[:] = 0.0
    predator.orientation = 0.0
    victim, survivor = world.agents["prey_0"], world.agents["prey_1"]
    victim.position[:] = (103.0, 100.0)
    victim.velocity[:] = 0.0
    victim.health = 0.5 * environment.metabolism.strike_damage
    survivor.position[:] = (20.0, 20.0)
    survivor.velocity[:] = 0.0

    _, rewards, terminations, truncations, infos = environment.step(
        {"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION, "prey_1": REST_ACTION}
    )
    assert world.step == environment.max_cycles
    assert terminations["prey_0"] is True and truncations["prey_0"] is False
    assert truncations["prey_1"] is True

    # The victim died holding nearly a full stomach, and reports none of it.
    assert float(world.energy[world.agent_index["prey_0"]]) > 0.9 * obs.MAX_ENERGY
    assert infos["prey_0"]["final_energy"] == 0.0
    assert rewards["prey_0"] == pytest.approx(DEATH_PENALTY)

    # The survivors report theirs, and are paid for it.
    for agent_id in ("prey_1", "predator_0"):
        banked = infos[agent_id]["final_energy"]
        row = world.agent_index[agent_id]
        assert banked == pytest.approx(float(world.energy[row]), abs=1e-4), agent_id
        assert banked > 0.0, agent_id
    assert rewards["prey_1"] == pytest.approx(
        PREY_SURVIVAL_REWARD + SURVIVAL_ENERGY_COEF * infos["prey_1"]["final_energy"]
    )


# --- Milestone 3b: damage, attribution, healing and the wounded slowdown -----


def _three_wolves(
    metabolism: MetabolismConfig | None = None, max_cycles: int = 64
) -> ApexMatrixEnv:
    """Return a 3-Predator, 1-Prey arena with everyone parked in strike geometry.

    All three Predators face the same Prey from inside the arc; which of them
    actually swings is decided by the actions each step, not by the geometry.
    """
    environment = ApexMatrixEnv(
        num_predators=3,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=max_cycles,
        metabolism=metabolism,
    )
    environment.reset(seed=SEED)
    world = environment.world
    prey = world.agents["prey_0"]
    prey.position[:] = (100.0, 100.0)
    prey.velocity[:] = 0.0
    for index, offset in enumerate((-3.0, 3.0, 0.0)):
        predator = world.agents[f"predator_{index}"]
        predator.velocity[:] = 0.0
        if offset == 0.0:
            predator.position[:] = (100.0, 97.0)
            predator.orientation = float(np.pi / 2.0)
        else:
            predator.position[:] = (100.0 + offset, 100.0)
            predator.orientation = 0.0 if offset < 0 else float(np.pi)
        predator.energy = 10.0
    return environment


def test_the_capture_split_follows_damage_dealt_over_the_preys_lifetime() -> None:
    """Unequal contributions across separate steps split the capture unequally.

    The other half of ``test_two_predators_striking_one_prey_split_the_capture_evenly``
    and the half that can actually fail. An even split among strikers passes that
    test by construction; here predator_0 lands a full strike and predator_1 lands
    into 25 remaining health a step later, so the shares must come out **2/3 and
    1/3** -- and the accounting has to reach back to a strike from a previous step to
    get there. Attribute only the killing step and predator_1 takes the whole
    capture; attribute raw rather than effective damage and the shares come out
    1/2 and 1/2.

    predator_2 never swings. It is standing in the same wedge as the others, so it
    is exactly the free-rider the proximity terms used to pay: it must receive no
    reward and no energy at all.

    ``captures`` goes to the **largest** contributor, predator_0, and not to the
    predator that struck last. That keeps team captures equal to prey deaths while
    the payout follows the work.
    """
    environment = _three_wolves()
    world = environment.world
    prey = world.agents["prey_0"]
    metabolism = environment.metabolism
    damage = metabolism.strike_damage

    # 75 health, so a full strike and then a strike into the remaining 25 are
    # exactly lethal and unequal. steps_since_struck is zeroed first: physiology
    # runs before triggers, so an untouched prey would otherwise regenerate a
    # fraction of a point and the shares would be 0.664/0.336 instead of exact.
    prey.health = 1.5 * damage
    world.steps_since_struck[:] = 0
    rest_drain = (metabolism.base_drain - metabolism.rest_regen) * FRAME_SKIP * DT

    first = environment.step(
        {
            "predator_0": TRIGGER_ACTION,
            "predator_1": REST_ACTION,
            "predator_2": REST_ACTION,
            "prey_0": REST_ACTION,
        }
    )[4]
    assert first["predator_0"]["damage_dealt"] == pytest.approx(damage)
    assert prey.alive is True
    assert prey.health == pytest.approx(0.5 * damage, abs=1e-4)

    _, rewards, terminations, _, infos = environment.step(
        {
            "predator_0": REST_ACTION,
            "predator_1": TRIGGER_ACTION,
            "predator_2": REST_ACTION,
            "prey_0": REST_ACTION,
        }
    )
    assert terminations["prey_0"] is True
    assert prey.alive is False
    # The killing blow was worth only the 25 health that was left.
    assert infos["predator_1"]["damage_dealt"] == pytest.approx(0.5 * damage, abs=1e-4)

    expected = {"predator_0": 2.0 / 3.0, "predator_1": 1.0 / 3.0, "predator_2": 0.0}
    for agent_id, share in expected.items():
        assert infos[agent_id]["capture_credit"] == pytest.approx(
            share, abs=1e-6
        ), agent_id
        assert rewards[agent_id] == pytest.approx(
            CAPTURE_REWARD * share + PREDATOR_ENERGY_DECAY, abs=1e-4
        ), agent_id
    assert sum(
        infos[agent_id]["capture_credit"] for agent_id in infos
    ) == pytest.approx(1.0, abs=1e-6)

    # Energy follows the same split, and the free-rider is fed nothing: two steps
    # of resting drain and not one unit of the kill.
    for agent_id, share in expected.items():
        assert world.agents[agent_id].energy == pytest.approx(
            10.0 - 2.0 * rest_drain + metabolism.capture_energy * share, abs=1e-3
        ), agent_id

    # The kill count is the largest contributor's, not the finisher's.
    assert infos["predator_0"]["captures"] == 1
    assert infos["predator_1"]["captures"] == 0
    assert infos["predator_2"]["captures"] == 0
    assert sum(infos[agent_id]["captures"] for agent_id in infos) == 1


def test_a_predator_that_dealt_no_damage_is_paid_nothing_for_a_teammates_kill() -> None:
    """Scavenging is not a strategy, measured on the whole team at once.

    Three Predators in one wedge, one of them swinging. The two that did not swing
    stand exactly where the retired pack-proximity term would have paid them, and
    they collect nothing but the per-step energy tick -- no reward share, no energy,
    no capture. Renormalize the split over strikers-in-range rather than over
    damage-holders and this fails.
    """
    environment = _three_wolves()
    world = environment.world
    prey = world.agents["prey_0"]
    metabolism = environment.metabolism
    prey.health = 0.5 * metabolism.strike_damage
    world.steps_since_struck[:] = 0

    _, rewards, _, _, infos = environment.step(
        {
            "predator_0": TRIGGER_ACTION,
            "predator_1": REST_ACTION,
            "predator_2": REST_ACTION,
            "prey_0": REST_ACTION,
        }
    )
    assert prey.alive is False
    assert infos["predator_0"]["capture_credit"] == pytest.approx(1.0)
    rest_drain = (metabolism.base_drain - metabolism.rest_regen) * FRAME_SKIP * DT
    for agent_id in ("predator_1", "predator_2"):
        assert infos[agent_id]["capture_credit"] == 0.0, agent_id
        assert infos[agent_id]["damage_dealt"] == 0.0, agent_id
        assert infos[agent_id]["captures"] == 0, agent_id
        assert rewards[agent_id] == pytest.approx(PREDATOR_ENERGY_DECAY), agent_id
        assert world.agents[agent_id].energy == pytest.approx(
            10.0 - rest_drain, abs=1e-4
        ), agent_id


def test_health_regenerates_so_that_damage_is_not_a_ratchet() -> None:
    """A wounded prey that breaks contact heals; one under attack does not.

    **The invariant that keeps this milestone from repeating the last one.** Without
    regeneration, damage is a ratchet: any prey that is ever touched dies eventually
    regardless of what it does, evasion buys nothing, and Milestone 3a's mutual
    starvation returns wearing a different costume. Delete the regeneration block in
    ``_update_physiology`` and the first assertion fails; delete the
    ``steps_since_struck`` gate and the second one does; delete the ``energy > 0``
    gate and the third does, by exactly one tick of regeneration.

    Every number is absolute, and the recovered amount is derived from the config
    rather than from the arena.
    """
    metabolism = MetabolismConfig()
    delay = metabolism.health_regen_delay
    held = 3 * delay

    # (a) Left alone after one strike, it recovers -- and by exactly the configured
    # rate over exactly the steps past the delay. The strike step itself resets the
    # counter, so the first regenerating step is delay + 1 steps later.
    environment = _duel(metabolism)
    prey = environment.world.agents["prey_0"]
    environment.step({"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION})
    wounded = float(prey.health)
    assert wounded == pytest.approx(obs.MAX_HEALTH - metabolism.strike_damage, abs=1e-4)
    for _ in range(held):
        environment.step({agent: REST_ACTION for agent in environment.agents})
    recovered = metabolism.health_regen * (held - delay) * FRAME_SKIP * DT
    assert recovered > 0.0, "the delay swallows the window, so this proves nothing"
    assert float(prey.health) == pytest.approx(wounded + recovered, abs=1e-3)
    assert float(prey.health) > wounded

    # (b) Under sustained attack it never recovers. The predator holds the trigger,
    # so a strike lands every STRIKE_COOLDOWN_STEPS steps and the counter never
    # reaches the delay: health is non-increasing for the whole run.
    hunted = _duel(metabolism)
    victim = hunted.world.agents["prey_0"]
    predator = hunted.world.agents["predator_0"]
    track = []
    while hunted.agents and victim.alive:
        predator.position[:] = (100.0, 100.0)
        predator.velocity[:] = 0.0
        predator.orientation = 0.0
        victim.position[:] = (103.0, 100.0)
        victim.velocity[:] = 0.0
        hunted.step({"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION})
        track.append(float(victim.health))
    assert (
        len(track) > obs.STRIKE_COOLDOWN_STEPS
    ), "it died before healing could have begun"
    assert (np.diff(track) <= 0.0).all(), "health rose while the prey was under attack"
    assert track[-1] == 0.0

    # (c) Starving, it cannot heal at all: the two gates are on opposite sides of
    # ``energy``, so regeneration can never cancel the starvation drain. Exact,
    # because dropping the energy gate leaves health falling anyway -- just by one
    # tick of regeneration less.
    starving = _still_arena(metabolism)
    hungry = starving.world.agents["prey_0"]
    hungry.health = WOUNDED_HEALTH
    for agent_id in starving.possible_agents:
        starving.world.agents[agent_id].energy = 0.0
    starving.step({agent: REST_ACTION for agent in starving.agents})
    assert float(hungry.health) == pytest.approx(
        WOUNDED_HEALTH - metabolism.starvation_health_drain * FRAME_SKIP * DT, abs=1e-4
    )


def test_a_wounded_agent_cannot_run_as_fast_as_a_healthy_one() -> None:
    """Damage costs top speed, which is what gives it a tactical consequence.

    A wound has to make the second strike easier or a pack has nothing to discover.
    This measures the **sustained** regime, where the speed cap binds:
    ``_wounded_speed_ratio`` in the effect sweep measures the one-step regime, where
    thrust authority binds. The two together pin both multiplications; drop the
    ``* wound`` on ``cap`` and the wounded agent reaches full MAX_SPEED and fails
    here, drop it on ``thrust`` and the sweep fails.

    Health is re-set every step so the measurement happens at one fixed health
    rather than at whatever regeneration drifted to, and the held value is asserted
    afterwards rather than assumed.
    """
    metabolism = MetabolismConfig()
    floor = metabolism.wounded_speed_floor

    def terminal_speed(health: float) -> float:
        """Return the speed a cruising agent settles at while held at ``health``."""
        environment = _lone_predator(metabolism)
        agent = environment.world.agents["predator_0"]
        agent.position[:] = (40.0, 40.0)
        agent.velocity[:] = 0.0
        agent.orientation = 0.0
        for _ in range(30):
            agent.health = health
            agent.energy = obs.MAX_ENERGY
            agent.stamina = obs.MAX_STAMINA
            # Marked as just struck, so regeneration is withheld and the agent acts
            # at one fixed health across all three physics ticks of the step.
            environment.world.steps_since_struck[:] = 0
            environment.step({"predator_0": CRUISE_ACTION})
        assert agent.health == pytest.approx(health)
        return float(np.hypot(*agent.velocity))

    healthy = terminal_speed(obs.MAX_HEALTH)
    wounded = terminal_speed(0.5 * obs.MAX_HEALTH)
    # The healthy agent is at the cruise cap; the wounded one is at a scaled cap.
    assert healthy == pytest.approx(obs.MAX_SPEED, rel=1e-3)
    scaled_cap = obs.MAX_SPEED * (floor + (1.0 - floor) * 0.5)
    assert wounded == pytest.approx(scaled_cap, rel=1e-3)
    assert wounded < healthy
    # Half health costs 30% of top speed, which is a property of the floor and holds
    # whatever strike_damage is. What one *strike* is worth is a separate figure and
    # moves with the damage, so it is derived rather than restated: at the shipped
    # 65.0 a once-struck prey sits at 35 health and keeps 61%, not the 70% Milestone
    # 3b's 50.0 bought.
    assert wounded / healthy == pytest.approx(0.7, abs=1e-3)
    struck = obs.MAX_HEALTH - MetabolismConfig().strike_damage
    once_struck = terminal_speed(struck)
    expected = floor + (1.0 - floor) * struck / obs.MAX_HEALTH
    assert once_struck / healthy == pytest.approx(expected, rel=2e-3)
    assert once_struck / healthy < wounded / healthy


def test_simultaneous_overkill_attributes_only_the_health_that_was_there() -> None:
    """Three strikers, 150 raw damage, a 100 health pool: 100 is attributed, not 150.

    The exact overkill arithmetic, deterministically. Attributing raw damage would
    credit health that never existed -- 150 against a 100 pool -- and the shares are
    normalized, so they would still come out at 1/3 apiece and no share-based
    assertion could see it. What sees it is the attribution total, which is what this
    checks. Replace the ``min(raw, remaining)`` scaling with the raw damage and the
    total reads 150.
    """
    environment = _three_wolves()
    world = environment.world
    prey = world.agents["prey_0"]
    victim = world.agent_index["prey_0"]
    damage = environment.metabolism.strike_damage
    assert 3.0 * damage > obs.MAX_HEALTH, "three strikes do not overkill at these rates"
    world.steps_since_struck[:] = 0

    _, rewards, _, _, infos = environment.step(
        {
            agent_id: TRIGGER_ACTION
            for agent_id in environment.agents
            if agent_id != "prey_0"
        }
        | {"prey_0": REST_ACTION}
    )
    assert prey.alive is False

    # Exactly the health that was there, spread evenly because the three raw claims
    # were equal.
    assert float(world.damage_dealt[:, victim].sum()) == pytest.approx(
        obs.MAX_HEALTH, abs=1e-3
    )
    for agent_id in ("predator_0", "predator_1", "predator_2"):
        row = world.agent_index[agent_id]
        assert float(world.damage_dealt[row, victim]) == pytest.approx(
            obs.MAX_HEALTH / 3.0, abs=1e-3
        ), agent_id
        assert infos[agent_id]["damage_dealt"] == pytest.approx(
            obs.MAX_HEALTH / 3.0, abs=1e-3
        ), agent_id
        assert infos[agent_id]["capture_credit"] == pytest.approx(
            1.0 / 3.0, abs=1e-6
        ), agent_id
        assert rewards[agent_id] == pytest.approx(
            CAPTURE_REWARD / 3.0 + PREDATOR_ENERGY_DECAY, abs=1e-4
        ), agent_id
    assert sum(infos[a]["capture_credit"] for a in infos) == pytest.approx(
        1.0, abs=1e-6
    )
    assert sum(infos[a]["captures"] for a in infos) == 1


def test_a_kill_still_pays_one_capture_when_a_wounder_has_died() -> None:
    """A contributor that starves before the kill is renormalized away, not dropped.

    The edge case the split cannot be trusted without. predator_0 wounds the prey and
    then starves; predator_1 finishes it two steps later. predator_0 has left the
    episode, so there is no reward slot to pay it into -- and its 50 damage must not
    simply vanish from the denominator either, or the kill would pay 0.5 of a capture
    and the invariant that one dead prey is worth exactly one CAPTURE_REWARD would
    hold only while everybody lived.

    Drop the living-contributor mask in ``_apply_damage`` and this raises a KeyError
    on the dead predator's missing events entry; that failure mode is why the mask is
    there rather than a filter applied afterwards. The damage history itself is
    deliberately **not** erased -- the attribution matrix still records what the dead
    predator did -- so what changes is who can be paid, not what happened.
    """
    environment = _three_wolves()
    world = environment.world
    prey = world.agents["prey_0"]
    wounder = world.agents["predator_0"]
    finisher = world.agents["predator_1"]
    metabolism = environment.metabolism
    world.steps_since_struck[:] = 0

    _, _, _, _, infos = environment.step(
        {
            "predator_0": TRIGGER_ACTION,
            "predator_1": REST_ACTION,
            "predator_2": REST_ACTION,
            "prey_0": REST_ACTION,
        }
    )
    assert infos["predator_0"]["damage_dealt"] == pytest.approx(
        metabolism.strike_damage
    )
    assert prey.alive is True

    # Starve the wounder out on the next step: no energy and a sliver of health.
    wounder.energy = 0.0
    wounder.health = 1.0
    _, _, _, _, infos = environment.step(
        {agent_id: REST_ACTION for agent_id in environment.agents}
    )
    assert infos["predator_0"]["starved"] is True
    assert wounder.alive is False
    assert "predator_0" not in environment.agents

    finisher.energy = 10.0
    _, rewards, _, _, infos = environment.step(
        {
            "predator_1": TRIGGER_ACTION,
            "predator_2": REST_ACTION,
            "prey_0": REST_ACTION,
        }
    )
    assert prey.alive is False
    assert "predator_0" not in infos
    # The whole capture goes to the only living contributor, and the total is still
    # exactly one.
    assert infos["predator_1"]["capture_credit"] == pytest.approx(1.0, abs=1e-6)
    assert infos["predator_2"]["capture_credit"] == 0.0
    assert sum(infos[a]["capture_credit"] for a in infos) == pytest.approx(
        1.0, abs=1e-6
    )
    assert infos["predator_1"]["captures"] == 1
    rest_drain = (metabolism.base_drain - metabolism.rest_regen) * FRAME_SKIP * DT
    assert finisher.energy == pytest.approx(
        10.0 - rest_drain + metabolism.capture_energy, abs=1e-3
    )
    assert rewards["predator_1"] == pytest.approx(
        CAPTURE_REWARD + PREDATOR_ENERGY_DECAY, abs=1e-4
    )
    # The history is intact: the dead predator's contribution is still recorded.
    victim = world.agent_index["prey_0"]
    dead_row = world.agent_index["predator_0"]
    assert float(world.damage_dealt[dead_row, victim]) == pytest.approx(
        metabolism.strike_damage
    )


def test_capture_credits_sum_to_one_per_kill_across_a_whole_lethal_rollout() -> None:
    """The split's central invariant, measured where it can actually break.

    The hand-placed split tests pin the arithmetic in two and three predator
    tableaux. This runs it through 300 steps of a crowded 40 m arena where prey are
    wounded by one predator and finished by another, contributors starve mid-episode,
    several strikes land on one prey in one step, and overkill is routine -- and
    asserts that total ``capture_credit`` paid still equals the number of prey killed,
    to float32.

    Two mutations were confirmed to fail it: paying every contributor a full capture
    instead of its share, and double-counting attributed damage. Two others were
    confirmed **not** to, and are pinned by deterministic tests instead rather than
    left to a rollout to stumble over -- normalization is scale-invariant, so raw
    over-attribution changes no share
    (``test_simultaneous_overkill_attributes_only_the_health_that_was_there``), and a
    contributor dying before the kill happens too rarely under random actions to rely
    on (``test_a_kill_still_pays_one_capture_when_a_wounder_has_died``). Restoring the
    instant kill also fails it.

    It is also the test that shows wounds exist at all: with two strikes to a kill,
    landed strikes must outnumber kills.
    """
    environment = ApexMatrixEnv(
        num_predators=8,
        num_prey=16,
        identity=NO_IDENTITY,
        num_obstacles=3,
        num_food=6,
        max_cycles=1000,
        arena_size=40.0,
    )
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    kills = 0
    eaten = 0
    paid = 0.0
    landed = 0
    for _ in range(300):
        if not environment.agents:
            break
        _, _, _, _, infos = environment.step(random_actions(environment, rng))
        kills += sum(info["captures"] for info in infos.values())
        eaten += sum(1 for info in infos.values() if info["captured"])
        paid += sum(info["capture_credit"] for info in infos.values())
        landed += sum(1 for info in infos.values() if info["damage_dealt"] > 0.0)

    assert kills > 0, "nothing was killed, so the split was never exercised"
    assert kills == eaten, "the kill count and the victims' death notices disagree"
    # One dead prey, one capture's worth of reward, no matter who did the work.
    assert paid == pytest.approx(float(kills), abs=1e-5 * max(kills, 1))
    # And a strike is no longer a kill: the surplus is the wounds inflicted.
    assert landed > kills, "every landed strike killed, so damage is not in effect"


def test_damage_attribution_never_exceeds_the_health_a_prey_had() -> None:
    """Attributed damage is bounded by the health pool it was taken from.

    The overkill guard, on live data. Several predators can land on one prey in one
    step for more raw damage than it had left, and attributing raw damage would pay
    for health that never existed -- inflating a share above what the prey was worth
    and, with the renormalization, quietly shifting reward between allies. Confirmed
    to fail on a double-counted ``damage_dealt`` write. It does **not** catch raw
    over-attribution on its own -- that needs three strikers landing on one prey in
    the same step, which random actions do not reliably produce -- so the exact
    overkill arithmetic is pinned deterministically by
    ``test_simultaneous_overkill_attributes_only_the_health_that_was_there`` and this
    is the population-wide bound beside it.

    **Regeneration is ON here, which is the change Milestone 3c makes to this
    test.** Through Milestone 3b it had to be switched off: attribution accumulated
    over a prey's lifetime and never decayed, so a prey that was wounded, healed and
    wounded again carried more attributed damage than it ever had health -- measured
    at 18.9% more across a run -- and the bound was simply not an invariant with
    healing on. ``_decay_attribution`` retires attribution in proportion to health
    regenerated, so the bound holds again, and it now holds in the arena the
    experiment actually runs in rather than only in one with healing disabled.

    Delete the ``_decay_attribution`` call from ``_update_physiology`` and the
    ``spent + health`` assertion fails on live data. The ``health_regen = 0`` control
    below shows the bound is not being satisfied merely by nothing ever healing.
    """
    environment = ApexMatrixEnv(
        num_predators=8,
        num_prey=16,
        identity=NO_IDENTITY,
        num_obstacles=0,
        num_food=4,
        max_cycles=1000,
        arena_size=30.0,
    )
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    healed = 0.0
    for _ in range(200):
        if not environment.agents:
            break
        before = environment.world.health.copy()
        alive = environment.world.alive.copy()
        environment.step(random_actions(environment, rng))
        rise = environment.world.health - before
        healed += float(rise[alive & (rise > 0.0)].sum())
    assert healed > 0.0, "nothing healed, so the decay was never exercised"

    world = environment.world
    received = world.damage_dealt.sum(axis=0)
    prey_rows = world.team_rows(obs.PREY, alive_only=False)
    assert received[prey_rows].max() > 0.0, "nothing was ever damaged"
    # Predators are never struck in this arena, so their columns must be untouched.
    assert received[world.team_rows(obs.PREDATOR, alive_only=False)].max() == 0.0
    overkilled = 0
    for row in prey_rows:
        spent = float(received[row])
        agent_id = world.agent_ids[row]
        assert spent <= obs.MAX_HEALTH + 1e-4, agent_id
        # Damage taken plus health still held cannot exceed the pool it came out of.
        # Starvation removes health too, so this is an inequality rather than an
        # identity; with the scaling removed it is violated outright.
        assert spent + float(world.health[row]) <= obs.MAX_HEALTH + 1e-4, agent_id
        if spent > environment.metabolism.strike_damage + 1e-4:
            overkilled += 1
    assert overkilled > 0, "no prey took more than one strike, so overkill is untested"

    # The control: the same arena with healing disabled satisfies the bound too, so
    # the assertions above are not passing merely because nothing ever healed.
    monotone = ApexMatrixEnv(
        num_predators=8,
        num_prey=16,
        identity=NO_IDENTITY,
        num_obstacles=0,
        num_food=4,
        max_cycles=1000,
        arena_size=30.0,
        metabolism=replace(MetabolismConfig(), health_regen=0.0),
    )
    monotone.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    for _ in range(200):
        if not monotone.agents:
            break
        monotone.step(random_actions(monotone, rng))
    dry = monotone.world.damage_dealt.sum(axis=0)
    dry_prey = monotone.world.team_rows(obs.PREY, alive_only=False)
    assert dry[dry_prey].max() <= obs.MAX_HEALTH + 1e-4


# --- Milestone 3c: the wound is visible, and its credit decays ----------------


def _wound_scene() -> tuple[ApexMatrixEnv, int, int]:
    """Return an arena with prey_0 parked three metres dead ahead of predator_0.

    Returns the environment and the density-block slot indices of predator_0's
    nearest **enemy** distance and health, which is where prey_0 must land.
    """
    environment = ApexMatrixEnv(
        num_predators=4,
        num_prey=8,
        num_obstacles=0,
        num_food=0,
        max_cycles=200,
        arena_size=80.0,
    )
    environment.reset(seed=SEED)
    world = environment.world
    hunter = world.agents["predator_0"]
    hunter.position[:] = (40.0, 40.0)
    hunter.velocity[:] = 0.0
    hunter.orientation = 0.0
    victim = world.agents["prey_0"]
    victim.position[:] = (43.0, 40.0)
    victim.velocity[:] = 0.0
    # Every other prey is pushed to the far corner so prey_0 is unambiguously the
    # nearest enemy and owns density slot 0 of the enemy half.
    for index in range(1, environment.num_prey):
        world.agents[f"prey_{index}"].position[:] = (78.0, 78.0 - 0.5 * index)
    enemy_half = (
        obs.SELF_STATE_DIM
        + obs.RAYCAST_DIM
        + obs.NEIGHBOR_FIELDS * obs.NEIGHBORS_PER_TEAM
    )
    return environment, enemy_half, enemy_half + 2


def test_a_wound_is_visible_to_a_predator_and_to_the_centralized_critic() -> None:
    """Milestone 3b's void premise, as an assertion. **The critical one.**

    Measured on the pre-3c layout: a prey dropped from 100 to 1 health three metres
    dead ahead of a predator changed ``max |obs delta| = 0.0000`` for every predator
    and ``0.0000`` for the centralized state. Only the victim perceived its own
    wound, so the entire damage mechanic was invisible to the agents meant to learn
    from it and "packs did not emerge" was a statement about unobservable
    information.

    Three things are pinned, and each fails on its own mutation:

    * the predator's observation **moves at all** when the prey is wounded -- drop
      the health write in ``_batch_density`` and the delta returns to 0.0000;
    * it moves at the **enemy health slot and nowhere else**, so a health value
      written into the distance or bearing field fails here rather than passing on a
      non-zero delta;
    * the **centralized state** moves too -- drop ``block[:, 6]`` from
      ``build_global_state`` and the critic is back to being unable to represent
      "this prey is nearly dead".
    """
    environment, distance_slot, health_slot = _wound_scene()
    world = environment.world
    victim = world.agents["prey_0"]

    before = obs.build_observations(world, list(world.agent_ids))
    state_before = environment.state()
    victim.health = 1.0
    after = obs.build_observations(world, list(world.agent_ids))
    state_after = environment.state()

    hunter_delta = np.abs(after["predator_0"] - before["predator_0"])
    assert hunter_delta.max() > 0.5, "a wound is still invisible to the predator"
    assert int(hunter_delta.argmax()) == health_slot
    # Nothing else in the vector moved, so the channel is the health channel.
    assert hunter_delta[distance_slot] == 0.0
    assert np.count_nonzero(hunter_delta) == 1
    assert after["predator_0"][health_slot] == pytest.approx(1.0 / obs.MAX_HEALTH)
    assert before["predator_0"][health_slot] == pytest.approx(1.0)

    # Every predator that ranks the victim among its four nearest enemies sees it.
    seers = [
        agent_id
        for agent_id in world.agent_ids
        if agent_id.startswith(obs.PREDATOR)
        and np.abs(after[agent_id] - before[agent_id]).max() > 0.5
    ]
    assert len(seers) == environment.num_predators

    state_delta = np.abs(state_after - state_before)
    assert state_delta.max() > 0.5, "the critic still cannot see the wound"
    row = world.agent_index["prey_0"]
    assert int(state_delta.argmax()) == row * obs.GLOBAL_STATE_PER_AGENT + 6
    assert np.count_nonzero(state_delta) == 1


def test_an_absent_neighbour_reads_as_absent_rather_than_as_a_healthy_one() -> None:
    """The padding value cannot be confused with a live reading.

    A living agent's health is strictly positive -- reaching zero is what kills it,
    and the density block ranks living agents only -- so a live reading lies in
    ``(0, 1]``. Padding with 1.0 would advertise an empty slot as a full-health
    neighbour, and 0.0 would make "nobody there" identical to "a neighbour on the
    point of death", which is the one reading this channel exists for.

    Checked with **three** prey alive against four slots, so the block is genuinely
    short rather than merely small, and under attrition rather than at reset.
    """
    environment = ApexMatrixEnv(
        num_predators=1,
        num_prey=3,
        num_obstacles=0,
        num_food=0,
        max_cycles=200,
        arena_size=80.0,
    )
    environment.reset(seed=SEED)
    world = environment.world
    for index, prey in enumerate(world.team_members(obs.PREY)):
        prey.position[:] = (20.0 + 5.0 * index, 20.0)
        prey.health = 100.0 - 30.0 * index
    world.agents["predator_0"].position[:] = (20.0, 24.0)

    vector = obs.build_observation("predator_0", world)
    enemy = (
        obs.SELF_STATE_DIM
        + obs.RAYCAST_DIM
        + obs.NEIGHBOR_FIELDS * obs.NEIGHBORS_PER_TEAM
    )
    health = vector[enemy + 2 :: obs.NEIGHBOR_FIELDS][: obs.NEIGHBORS_PER_TEAM]
    # Three live readings, strictly positive and all different; one empty slot.
    assert health[0] == pytest.approx(1.0)
    assert health[1] == pytest.approx(0.7)
    assert health[2] == pytest.approx(0.4)
    assert health[3] == obs.ABSENT_NEIGHBOR_HEALTH
    assert obs.ABSENT_NEIGHBOR_HEALTH < 0.0
    assert (health[:3] > 0.0).all()
    # And the ally half is entirely empty for a lone predator.
    ally_health = obs.SELF_STATE_DIM + obs.RAYCAST_DIM + 2
    allies = vector[ally_health : enemy : obs.NEIGHBOR_FIELDS]
    np.testing.assert_array_equal(
        allies, np.full(obs.NEIGHBORS_PER_TEAM, obs.ABSENT_NEIGHBOR_HEALTH)
    )
    # The observation space still contains it, so -1.0 is inside the declared bounds.
    assert environment.observation_space("predator_0").contains(vector)


def test_attribution_decays_in_proportion_to_the_health_a_prey_heals() -> None:
    """A wound the prey recovered from stops being credited to anyone.

    Milestone 3b accumulated attribution over a victim's whole life and never
    decayed it, and the measured consequence was that **18.9% of all attributed
    damage had been healed back and was still being paid for** -- so the reward
    priced one lone wound followed by a recovery exactly as highly as the same
    damage delivered simultaneously.

    Two properties, and the second is the one that keeps the split meaningful:

    * the total decays by **exactly** the health regenerated, so
      ``sum(damage_dealt[:, victim])`` tracks the health the prey is actually
      missing rather than every point ever taken off it;
    * every contributor is scaled by the same factor, so **relative shares do not
      move**. Healing removes credit from all of them together; it does not
      redistribute it between them.

    Delete the ``_decay_attribution`` call and the first block fails by the whole
    regenerated amount. Decay only the largest contributor -- or subtract a flat
    amount from each rather than a proportional one -- and the share assertion fails.
    """
    # A quarter of the health pool per strike, so three strikes leave the prey alive
    # and holding an unequal attribution. At the shipped 65.0 two strikes are always
    # lethal, so no configuration of the shipped rates can produce a live prey with
    # two contributors on it -- which is the state this test needs.
    metabolism = replace(MetabolismConfig(), strike_damage=0.25 * obs.MAX_HEALTH)
    environment = _three_wolves(metabolism, max_cycles=200)
    world = environment.world
    prey = world.agents["prey_0"]
    victim = world.agent_index["prey_0"]
    delay = metabolism.health_regen_delay

    def hold(steps: int, striker: str | None = None) -> None:
        """Advance ``steps`` steps, with at most ``striker`` swinging, nobody hungry."""
        for _ in range(steps):
            for agent_id in environment.possible_agents:
                world.agents[agent_id].energy = obs.MAX_ENERGY
            environment.step(
                {
                    agent: (TRIGGER_ACTION if agent == striker else REST_ACTION)
                    for agent in environment.agents
                }
            )

    # predator_0 swings twice, one strike cooldown apart, and predator_1 once, so the
    # two standing contributions are 2:1 and a decay that reshuffles credit shows up.
    world.steps_since_struck[:] = 0
    hold(1, "predator_0")
    hold(obs.STRIKE_COOLDOWN_STEPS - 1)
    hold(1, "predator_0")
    hold(1, "predator_1")
    assert float(prey.health) == pytest.approx(
        obs.MAX_HEALTH - 3.0 * metabolism.strike_damage, abs=1e-4
    ), "the strikes did not all land, so the attribution under test is not 2:1"
    attributed = world.damage_dealt[:, victim].copy()
    total = float(attributed.sum())
    assert prey.alive is True
    assert total > 0.0
    assert float(attributed[world.agent_index["predator_0"]]) > float(
        attributed[world.agent_index["predator_1"]]
    ), "the two contributions are equal, so a reshuffle would be invisible"
    shares = attributed / total
    health_before = float(prey.health)

    # Break contact and let it heal past the delay. Predators are moved out of range
    # so nothing lands, and everyone is fed so nothing starves.
    for predator in world.team_members(obs.PREDATOR):
        predator.position[:] = (10.0, 10.0)
    held = 3 * delay
    hold(held)

    healed = float(prey.health) - health_before
    recovered = metabolism.health_regen * (held - delay) * FRAME_SKIP * DT
    assert healed == pytest.approx(recovered, abs=1e-3)
    assert healed > 0.0, "the delay swallowed the window, so this proves nothing"

    decayed = world.damage_dealt[:, victim]
    assert float(decayed.sum()) == pytest.approx(total - healed, abs=1e-3)
    # Exactly the health it is missing, which is the invariant the split rests on.
    assert float(decayed.sum()) == pytest.approx(
        obs.MAX_HEALTH - float(prey.health), abs=1e-3
    )
    # Shares are untouched: healing takes credit off everybody, proportionally.
    np.testing.assert_allclose(decayed / decayed.sum(), shares, atol=1e-6)


def test_attribution_cannot_decay_below_zero_when_starvation_took_the_health() -> None:
    """A prey that starved, ate, and healed cannot drive attribution negative.

    Starvation removes health with nobody to attribute it to, so the health a prey
    regenerates can legitimately exceed everything any predator ever took off it. The
    clamp is what stops the pool going negative and the shares going ``nan``; drop
    the ``np.maximum(..., 0.0)`` and the total reads below zero here.
    """
    # A fast regeneration, so the prey can heal further than any strike ever took off
    # it inside one episode. Legal: 20/s over one 10 step cycle undoes 20 health
    # against a 65 health strike, so a lone attacker still makes net progress.
    metabolism = replace(MetabolismConfig(), health_regen=20.0, health_regen_delay=0)
    environment = _duel(metabolism)
    world = environment.world
    prey = world.agents["prey_0"]
    victim = world.agent_index["prey_0"]

    environment.step({"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION})
    wounded = float(world.damage_dealt[:, victim].sum())
    assert wounded == pytest.approx(metabolism.strike_damage, abs=1e-4)
    # Starve it almost to death, then feed it and let it heal back to full.
    prey.health = 1.0
    world.agents["predator_0"].position[:] = (10.0, 10.0)
    for _ in range(60):
        if not environment.agents:
            break
        for agent_id in environment.possible_agents:
            world.agents[agent_id].energy = obs.MAX_ENERGY
        environment.step({agent: REST_ACTION for agent in environment.agents})

    assert float(prey.health) == pytest.approx(obs.MAX_HEALTH, abs=1e-4)
    assert float(prey.health) - 1.0 > wounded, "it did not heal past what it was owed"
    assert float(world.damage_dealt[:, victim].sum()) == 0.0
    assert (world.damage_dealt >= 0.0).all()


def test_simultaneous_damage_outearns_the_same_damage_spread_over_a_recovery() -> None:
    """The incentive C2 exists to create, priced in reward rather than asserted.

    Two predators each land one strike on the same prey, at a quarter of the health
    pool apiece so neither pairing is lethal on its own.

    * **Together, in one step:** both contributions stand, and the pair holds half
      the pool between them.
    * **Separated by a recovery window:** the prey heals the first wound off, the
      first predator's credit decays to nothing, and after the second strike the pair
      holds only the second wound.

    Under Milestone 3b's non-decaying attribution both cases held the same total, so
    sequential lone wounding was priced exactly like simultaneous joint wounding --
    the reverse of the mechanic's purpose. Delete ``_decay_attribution`` and the two
    totals become equal and this fails.
    """
    metabolism = replace(MetabolismConfig(), strike_damage=0.25 * obs.MAX_HEALTH)

    together = _three_wolves(metabolism, max_cycles=200)
    world = together.world
    world.steps_since_struck[:] = 0
    for agent_id in together.possible_agents:
        world.agents[agent_id].energy = obs.MAX_ENERGY
    together.step(
        {
            "predator_0": TRIGGER_ACTION,
            "predator_1": TRIGGER_ACTION,
            "predator_2": REST_ACTION,
            "prey_0": REST_ACTION,
        }
    )
    victim = world.agent_index["prey_0"]
    joint = float(world.damage_dealt[:, victim].sum())
    assert world.agents["prey_0"].alive is True
    assert joint == pytest.approx(2.0 * metabolism.strike_damage, abs=1e-4)
    assert int(np.count_nonzero(world.damage_dealt[:, victim] > 0.0)) == 2

    apart = _three_wolves(metabolism, max_cycles=400)
    world = apart.world
    prey = world.agents["prey_0"]
    victim = world.agent_index["prey_0"]
    parked = [world.agents[f"predator_{i}"].position.copy() for i in range(3)]

    def hold(steps: int, striker: str | None = None) -> None:
        """Advance ``steps`` steps, with at most ``striker`` swinging, nobody hungry."""
        for _ in range(steps):
            for agent_id in apart.possible_agents:
                world.agents[agent_id].energy = obs.MAX_ENERGY
            apart.step(
                {
                    agent: (TRIGGER_ACTION if agent == striker else REST_ACTION)
                    for agent in apart.agents
                }
            )

    world.steps_since_struck[:] = 0
    hold(1, "predator_0")
    assert float(world.damage_dealt[:, victim].sum()) == pytest.approx(
        metabolism.strike_damage, abs=1e-4
    )

    # Break contact for long enough to heal the first wound off entirely.
    for predator in world.team_members(obs.PREDATOR):
        predator.position[:] = (10.0, 10.0)
    gap = metabolism.health_regen_delay + int(
        np.ceil(metabolism.strike_damage / (metabolism.health_regen * FRAME_SKIP * DT))
    )
    hold(gap)
    assert float(prey.health) == pytest.approx(obs.MAX_HEALTH, abs=1e-3)
    assert (
        float(world.damage_dealt[:, victim].sum()) == 0.0
    ), "a fully recovered wound is still credited to its author"

    for index, position in enumerate(parked):
        world.agents[f"predator_{index}"].position[:] = position
    hold(1, "predator_1")
    separated = float(world.damage_dealt[:, victim].sum())
    assert prey.alive is True
    assert separated == pytest.approx(metabolism.strike_damage, abs=1e-4)
    # The same two strikes, worth half as much when they are taken in turns.
    assert separated == pytest.approx(0.5 * joint, abs=1e-3)
    assert joint > separated


def test_the_strike_cadence_is_the_cooldown_itself_not_one_more() -> None:
    """A lone predator resolves one strike every STRIKE_COOLDOWN_STEPS steps.

    **10, not 11.** ``_advance_timers`` runs before the trigger gate, so a cooldown
    set on step ``n`` has decremented to zero by step ``n + 10``. Stated as
    ``STRIKE_COOLDOWN_STEPS + 1`` in six places through Milestone 3b, including the
    ``__post_init__`` guard that divides by it -- which put the out-healing boundary
    at 10/11 of the true rate.

    The regenerating window inside one cycle is asserted alongside it, because that
    is the quantity the guard actually uses: it is
    ``STRIKE_COOLDOWN_STEPS - health_regen_delay`` decision steps, and the measured
    net health lost per cycle has to match ``strike_damage`` minus ``health_regen``
    over exactly that many. At the retired ``+ 1`` the predicted net is 0.6 against a
    measured 1.0, so the two disagree and this fails.
    """
    damage = 5.0
    regen = 4.0
    metabolism = MetabolismConfig(
        strike_damage=damage, health_regen=regen, health_regen_delay=0
    )
    environment = ApexMatrixEnv(
        num_predators=1,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=200,
        arena_size=200.0,
        metabolism=metabolism,
    )
    environment.reset(seed=SEED)
    world = environment.world
    predator, prey = world.agents["predator_0"], world.agents["prey_0"]

    landings: list[tuple[int, float]] = []
    for step in range(1, 61):
        predator.position[:] = (100.0, 100.0)
        predator.velocity[:] = 0.0
        predator.orientation = 0.0
        predator.energy = obs.MAX_ENERGY
        prey.position[:] = (100.0 + 0.6 * STRIKE_RANGE, 100.0)
        prey.velocity[:] = 0.0
        prey.energy = obs.MAX_ENERGY
        _, _, _, _, infos = environment.step(
            {"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION}
        )
        if infos["predator_0"]["damage_dealt"] > 0.0:
            landings.append((step, float(prey.health)))

    steps = [step for step, _ in landings]
    assert len(steps) > 4, "the predator never got a run of swings in"
    assert steps[0] == 1
    gaps = np.diff(steps)
    np.testing.assert_array_equal(gaps, np.full(gaps.size, obs.STRIKE_COOLDOWN_STEPS))
    assert int(gaps[0]) != obs.STRIKE_COOLDOWN_STEPS + 1

    regenerating = obs.STRIKE_COOLDOWN_STEPS - metabolism.health_regen_delay
    healed = regen * regenerating * FRAME_SKIP * DT
    assert damage - healed == pytest.approx(1.0, abs=1e-9)
    net = [before - after for (_, before), (_, after) in zip(landings, landings[1:])]
    for observed in net:
        assert observed == pytest.approx(damage - healed, abs=1e-4)


def test_the_out_healing_guard_is_only_a_degeneracy_boundary() -> None:
    """What ``__post_init__`` does and does not promise, measured both ways.

    Milestone 3b's docstring claimed the out-healing guard prevents healing
    outpacing a lone attacker "so no single predator could ever kill". It does not:
    it refuses rates with **zero or negative** net progress per strike cycle, and
    nothing more. ``strike_damage=5, health_regen=4, health_regen_delay=0`` nets 1.0
    health per cycle, is accepted, and leaves a prey at 79.6 health after a whole
    200 step episode of uninterrupted striking -- 100 cycles, i.e. 991 decision
    steps, to finish one kill.

    The restatement in ``__post_init__`` is the fix and this is the measurement
    behind it. The episode-aware alternative was rejected deliberately:
    ``max_cycles`` belongs to the arena, not to a set of metabolic rates, and
    enforcing it here would refuse the legitimately short arenas the truncation tests
    build.
    """
    slow = MetabolismConfig(strike_damage=5.0, health_regen=4.0, health_regen_delay=0)
    healed = (
        slow.health_regen
        * (obs.STRIKE_COOLDOWN_STEPS - slow.health_regen_delay)
        / DECISION_HZ
    )
    assert healed == pytest.approx(4.0)
    assert healed < slow.strike_damage, "this config is refused, so nothing is shown"

    environment = ApexMatrixEnv(
        num_predators=1,
        num_prey=1,
        num_obstacles=0,
        num_food=0,
        max_cycles=200,
        arena_size=200.0,
        metabolism=slow,
    )
    environment.reset(seed=SEED)
    world = environment.world
    predator, prey = world.agents["predator_0"], world.agents["prey_0"]
    while environment.agents:
        predator.position[:] = (100.0, 100.0)
        predator.velocity[:] = 0.0
        predator.orientation = 0.0
        predator.energy = obs.MAX_ENERGY
        prey.position[:] = (100.0 + 0.6 * STRIKE_RANGE, 100.0)
        prey.velocity[:] = 0.0
        prey.energy = obs.MAX_ENERGY
        environment.step({"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION})

    assert world.step == environment.max_cycles
    assert prey.alive is True, "the guard's boundary config did finish a kill"
    assert float(prey.health) == pytest.approx(79.6, abs=0.5)
    # Positive net progress is the whole of what the guard establishes, and it holds.
    cycles = obs.MAX_HEALTH / (slow.strike_damage - healed)
    assert cycles == pytest.approx(100.0)
    assert 1 + (cycles - 1) * obs.STRIKE_COOLDOWN_STEPS > environment.max_cycles


# --- Milestone 3d: the price of a swing --------------------------------------
# Two explanations for why packs do not form were undistinguished at the end of
# Milestone 3c: Predators cannot aim well enough for coordination to pay, or a
# swing is free so there is no reason to gate the trigger. Charging for the swing
# separates them, and every test below is about a cost charged on the **attempt**.
# Charging it on the hit instead would pay for exactly the behaviour under test,
# so each assertion is written to fail if the charge ever moves into
# ``_apply_damage``.

# A price well inside the measured expected return of an attempt (2.71 energy on
# runs/m3c_sight), so these arenas sit where the sweep does rather than in the
# degenerate region where swinging never pays at all.
SWING_COST = 4.0
# The swing priced, and every drain switched off. The boundary cases below assert
# exact equality on energy, and three physics ticks of float32 drain would leave
# nothing exact to assert.
COSTLY_SWING = replace(NO_METABOLISM, strike_energy_cost=SWING_COST)


def _swing_arena(
    metabolism: MetabolismConfig,
    energy: float,
    prey_at: tuple[float, float] | None = None,
    prey_health: float | None = None,
) -> ApexMatrixEnv:
    """Return a reset arena holding one Predator at ``energy``, facing +x.

    ``prey_at`` places a single stationary Prey; ``None`` builds an arena with no
    Prey in it at all, so a swing has nothing to resolve against.
    """
    environment = ApexMatrixEnv(
        num_predators=1,
        num_prey=0 if prey_at is None else 1,
        num_obstacles=0,
        num_food=0,
        max_cycles=32,
        metabolism=metabolism,
    )
    environment.reset(seed=SEED)
    predator = environment.world.agents["predator_0"]
    predator.position[:] = (100.0, 100.0)
    predator.velocity[:] = 0.0
    predator.orientation = 0.0
    predator.energy = energy
    if prey_at is not None:
        prey = environment.world.agents["prey_0"]
        prey.position[:] = prey_at
        prey.velocity[:] = 0.0
        if prey_health is not None:
            prey.health = prey_health
    return environment


def _swing(environment: ApexMatrixEnv) -> dict:
    """Pull the trigger once, with any Prey resting, and return the infos."""
    actions = {"predator_0": TRIGGER_ACTION}
    if "prey_0" in environment.agents:
        actions["prey_0"] = REST_ACTION
    return environment.step(actions)[4]


def test_a_resolved_swing_costs_the_same_whether_it_misses_wounds_or_kills() -> None:
    """The price is charged on the attempt and the outcome does not discount it.

    Three swings from the same energy: one into empty space, one into a healthy
    Prey (a wound), one into a Prey with half a strike's health left (a kill). All
    three pay ``strike_energy_cost``. The kill additionally collects
    ``capture_energy``, which is a separate transaction and is subtracted back out
    here rather than left to hide the charge.

    Charge on the hit instead -- move ``world.energy[rows] -= cost`` into
    ``_apply_damage`` -- and the miss stops paying while the other two still do.
    That is the one variant which rewards firing at a target the policy has
    already found, and it is the failure this test exists to catch.
    """
    start = 10.0
    damage = COSTLY_SWING.strike_damage

    miss = _swing_arena(COSTLY_SWING, start)
    infos = _swing(miss)
    assert infos["predator_0"]["damage_dealt"] == 0.0, "there was nothing to hit"
    missed_energy = float(miss.world.agents["predator_0"].energy)

    wound = _swing_arena(COSTLY_SWING, start, prey_at=(103.0, 100.0))
    infos = _swing(wound)
    assert infos["predator_0"]["damage_dealt"] == pytest.approx(damage)
    assert infos["predator_0"]["captures"] == 0, "this swing was meant to wound"
    assert wound.world.agents["prey_0"].alive is True
    wounded_energy = float(wound.world.agents["predator_0"].energy)

    kill = _swing_arena(
        COSTLY_SWING, start, prey_at=(103.0, 100.0), prey_health=0.5 * damage
    )
    infos = _swing(kill)
    assert infos["predator_0"]["captures"] == 1, "this swing was meant to kill"
    assert infos["predator_0"]["capture_credit"] == pytest.approx(1.0)
    killed_energy = float(kill.world.agents["predator_0"].energy)

    # Absolute, so a charge of the wrong size fails here rather than downstream.
    assert missed_energy == pytest.approx(start - SWING_COST)
    assert wounded_energy == pytest.approx(start - SWING_COST)
    assert killed_energy == pytest.approx(
        start - SWING_COST + COSTLY_SWING.capture_energy
    )
    # And relative: the swing cost the same in all three, which is the symmetry
    # that makes the sweep a treatment rather than a reward for landing hits.
    paid = [
        start - missed_energy,
        start - wounded_energy,
        start + COSTLY_SWING.capture_energy - killed_energy,
    ]
    for spent in paid:
        assert spent == pytest.approx(SWING_COST)


def test_the_cooldown_gate_refuses_a_swing_without_charging_for_it() -> None:
    """A pull discarded by the cooldown is free, because it never resolved.

    ``_resolve_strikes`` spends the cooldown and the price on the same predicate,
    so the ~75% of Predator steps that are on cooldown must cost nothing. A policy
    that holds the trigger down would otherwise be billed ten times per swing, and
    the sweep would be measuring trigger *duty* rather than the price of a swing.

    Charge before the cooldown test -- or in ``_resolve_triggers``, which is the
    natural-looking place -- and the nine steps after the first swing bill nine
    further ``strike_energy_cost``.
    """
    start = 50.0
    environment = _swing_arena(COSTLY_SWING, start, prey_at=(103.0, 100.0))
    predator = environment.world.agents["predator_0"]
    prey = environment.world.agents["prey_0"]

    def park() -> None:
        """Hold the Prey in the arc, healthy, so no swing here ever kills.

        A kill would credit ``capture_energy`` and, against the cap, hide the
        charge this test is reading.
        """
        prey.position[:] = (103.0, 100.0)
        prey.velocity[:] = 0.0
        prey.health = obs.MAX_HEALTH

    _swing(environment)
    assert int(predator.cooldown) == obs.STRIKE_COOLDOWN_STEPS
    after_first = float(predator.energy)
    assert after_first == pytest.approx(start - SWING_COST)

    for _ in range(obs.STRIKE_COOLDOWN_STEPS - 1):
        park()
        infos = _swing(environment)
        assert infos["predator_0"]["damage_dealt"] == 0.0, "a swing resolved early"
        assert float(predator.energy) == pytest.approx(
            after_first
        ), "a pull refused by the cooldown was charged for"
    assert int(predator.cooldown) > 0

    # The next one resolves, and that one is charged -- so the loop above is not
    # passing because the price stopped working altogether.
    park()
    infos = _swing(environment)
    assert infos["predator_0"]["damage_dealt"] > 0.0, "the cadence never came round"
    assert float(predator.energy) == pytest.approx(after_first - SWING_COST)


def test_a_predator_that_cannot_afford_a_swing_does_not_swing_at_all() -> None:
    """Below the price the pull is refused upstream of everything a swing does.

    Not a discounted swing and not one on credit. No cooldown is spent, no target
    is sought, and the Prey behind the Predator -- inside ``EVASION_RADIUS`` and
    outside the strike arc, so a *resolved* swing would miss it and pay it evasion
    credit -- is paid nothing. The option is intact, which is the part that
    matters: the same pull on a later step is not wasted.

    One float32 step is the whole test. At exactly the price the swing resolves and
    lands the Predator on precisely zero energy; one ulp below it, nothing happens
    at all. Relax the predicate to ``energy > cost`` and the first case becomes the
    second; drop the affordability term and the second becomes the first.
    """
    behind = (100.0 - 0.5 * EVASION_RADIUS, 100.0)
    assert 0.5 * EVASION_RADIUS > STRIKE_RANGE, "the Prey is inside the arc's reach"

    exact = _swing_arena(COSTLY_SWING, SWING_COST, prey_at=behind)
    predator = exact.world.agents["predator_0"]
    infos = _swing(exact)
    assert int(predator.cooldown) == obs.STRIKE_COOLDOWN_STEPS
    assert float(predator.energy) == 0.0, "the last affordable swing left change"
    assert infos["prey_0"]["evaded_strike"] is True, "the swing never resolved"
    assert infos["predator_0"]["damage_dealt"] == 0.0

    short = float(np.nextafter(np.float32(SWING_COST), np.float32(0.0)))
    assert short < SWING_COST
    refused = _swing_arena(COSTLY_SWING, short, prey_at=behind)
    predator = refused.world.agents["predator_0"]
    infos = _swing(refused)
    assert int(predator.cooldown) == 0, "a refused pull spent the cooldown"
    assert float(predator.energy) == pytest.approx(short), "it paid for nothing"
    assert infos["prey_0"]["evaded_strike"] is False, "a refused swing was evaded"

    # And it sought no target either: the refusal is upstream of the arc test, so
    # a Prey standing in the wedge is untouched rather than struck for free.
    in_reach = _swing_arena(COSTLY_SWING, short, prey_at=(103.0, 100.0))
    infos = _swing(in_reach)
    assert infos["predator_0"]["damage_dealt"] == 0.0
    assert float(in_reach.world.agents["prey_0"].health) == pytest.approx(
        obs.MAX_HEALTH
    )
    assert int(in_reach.world.agents["predator_0"].cooldown) == 0


def test_only_the_predator_that_swung_pays_for_it() -> None:
    """The charge lands on the striker's row and on no other.

    Two Predators at the same energy, one pulling the trigger and one resting.
    Charging ``world.energy[world.is_predator]`` rather than
    ``world.energy[rows]`` is completely invisible in a one-Predator arena -- it
    survived every other test in this section -- and it would bill the whole team
    for one swing, so the sweep would charge four times the price it configured.

    Both Predators swinging in the same step pay exactly one price each, which is
    the other half of the same indexing: a per-row charge must not become a
    per-team one in either direction.

    **The pulls have to disagree with the swings, and above they never do.**
    ``_resolve_strikes`` charges ``rows`` -- the pullers that are off cooldown
    *and* can afford the price -- filtered out of ``striking``, which is every
    trigger-pulling live Predator. Substituting one for the other is invisible
    while every puller resolves, which is exactly the four cases above; and no
    single-Predator arena in this section can see it either, because they return
    at ``if not rows.size`` before the charge line whenever the pull is refused.
    So the two cases below put a resolving swing and a refused pull in the *same*
    step, once refused by the cooldown and once by the price. Under
    ``world.energy[striking] -= cost`` the refused Predator is billed
    ``SWING_COST`` for a swing it never made -- while its cooldown, correctly,
    goes untouched.
    """

    def two_predators(
        triggers: tuple[bool, bool],
        energies: tuple[float, float] = (50.0, 50.0),
        cooldowns: tuple[int, int] = (0, 0),
    ) -> WorldState:
        """Return the world after one step of the given pulls, energies, cooldowns."""
        environment = ApexMatrixEnv(
            num_predators=2,
            num_prey=0,
            num_obstacles=0,
            num_food=0,
            max_cycles=32,
            metabolism=COSTLY_SWING,
        )
        environment.reset(seed=SEED)
        world = environment.world
        for index, position in enumerate([(100.0, 100.0), (140.0, 140.0)]):
            agent = world.agents[f"predator_{index}"]
            agent.position[:] = position
            agent.velocity[:] = 0.0
            agent.orientation = 0.0
            agent.energy = energies[index]
            agent.cooldown = cooldowns[index]
        environment.step(
            {
                f"predator_{index}": TRIGGER_ACTION if pull else REST_ACTION
                for index, pull in enumerate(triggers)
            }
        )
        return world

    def rested(triggers: tuple[bool, bool]) -> list[float]:
        """Return both energies after one step from a rested, equal-energy pair."""
        world = two_predators(triggers)
        assert int(world.agents["predator_0"].cooldown) == (
            obs.STRIKE_COOLDOWN_STEPS if triggers[0] else 0
        )
        return [float(world.agents[f"predator_{i}"].energy) for i in (0, 1)]

    assert rested((True, False)) == [50.0 - SWING_COST, 50.0]
    assert rested((False, True)) == [50.0, 50.0 - SWING_COST]
    assert rested((True, True)) == [50.0 - SWING_COST] * 2
    assert rested((False, False)) == [50.0, 50.0]

    # Both pull, only predator_0 is off cooldown. ``_advance_timers`` decrements
    # before the gate, so a pre-step 5 arrives at 4 and that pull is discarded --
    # and a discarded pull is free, which the cooldown test asserts one row at a
    # time and cannot assert beside a swing that did resolve.
    waiting = 5
    on_cooldown = two_predators((True, True), cooldowns=(0, waiting))
    assert float(on_cooldown.agents["predator_0"].energy) == 50.0 - SWING_COST
    assert (
        float(on_cooldown.agents["predator_1"].energy) == 50.0
    ), "a Predator that pulled while on cooldown was billed for a swing it never made"
    assert (
        int(on_cooldown.agents["predator_1"].cooldown) == waiting - 1
    ), "the pull made on cooldown resolved, so this is not the state under test"

    # Both pull off cooldown; predator_1 is one energy short of the price. The
    # refusal is the affordability term rather than the cooldown, and it has to be
    # just as free -- this is the case a sweep at a non-zero price spends 47-59% of
    # its ready steps in.
    broke = two_predators((True, True), energies=(50.0, SWING_COST - 1.0))
    assert float(broke.agents["predator_0"].energy) == 50.0 - SWING_COST
    assert (
        float(broke.agents["predator_1"].energy) == SWING_COST - 1.0
    ), "a Predator that could not afford the swing was billed for it anyway"
    assert (
        int(broke.agents["predator_1"].cooldown) == 0
    ), "a refused pull spent the cooldown, so the refusal is not upstream after all"


def test_a_swing_priced_at_zero_is_a_no_op_even_for_a_predator_on_empty() -> None:
    """Zero energy at zero price still swings, and that is load-bearing.

    The Milestone 3d sweep's control arm is ``strike_energy_cost = 0.0``, and it is
    a valid control only if it is the pre-3d arena *exactly* rather than nearly.
    Energy is floored at zero by ``_update_physiology``, so ``energy >= 0.0`` holds
    for every living row and the price can refuse nothing; ``energy > 0.0`` would
    silently disarm a starving Predator's last swing, and the control would then be
    measuring an arena Milestone 3c was never measured in.
    """
    assert MetabolismConfig().strike_energy_cost == 0.0, "the shipped price is not zero"

    starving = _swing_arena(NO_METABOLISM, 0.0, prey_at=(103.0, 100.0))
    assert starving.metabolism.strike_energy_cost == 0.0
    predator = starving.world.agents["predator_0"]
    infos = _swing(starving)
    assert float(predator.energy) == 0.0
    assert int(predator.cooldown) == obs.STRIKE_COOLDOWN_STEPS
    assert infos["predator_0"]["damage_dealt"] > 0.0, "an empty Predator was disarmed"


def test_the_price_of_a_swing_is_visible_in_the_striker_s_own_observation() -> None:
    """The treatment reaches the policy that pays it, through exactly one number.

    Milestone 3b shipped a treatment no agent could observe -- a Prey dropped from
    100 health to 1 changed zero bits of every Predator's observation -- and the
    negative result it produced was void for that reason. This is the same check
    run *before* the experiment instead of after it: the same swing under two
    prices differs in self-state index 4, by exactly
    ``strike_energy_cost / MAX_ENERGY``, and nowhere else.

    The Prey's observation is asserted unchanged in the same breath. Neighbours
    expose health and not energy, so the price is information the striker holds and
    its victim does not.
    """
    free = _swing_arena(NO_METABOLISM, 50.0, prey_at=(103.0, 100.0))
    costly = _swing_arena(COSTLY_SWING, 50.0, prey_at=(103.0, 100.0))
    free_obs = free.step({"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION})[0]
    costly_obs = costly.step({"predator_0": TRIGGER_ACTION, "prey_0": REST_ACTION})[0]

    delta = costly_obs["predator_0"] - free_obs["predator_0"]
    assert delta.shape == (OBS_DIM,)
    assert delta[4] == pytest.approx(-SWING_COST / obs.MAX_ENERGY, abs=1e-7)
    assert int(np.argmax(np.abs(delta))) == 4
    elsewhere = np.delete(delta, 4)
    assert float(np.abs(elsewhere).max()) == 0.0, "the price moved something else"
    np.testing.assert_array_equal(costly_obs["prey_0"], free_obs["prey_0"])


@pytest.mark.perf
def test_environment_exceeds_one_thousand_steps_per_second() -> None:
    """Acceptance criterion: the arena sustains >1,000 decision steps/sec.

    Actions are generated up front so the measurement covers environment work
    only, and a short warm-up absorbs first-call NumPy overhead.
    """
    environment = ApexMatrixEnv(max_cycles=100_000)
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    scripted = [random_actions(environment, rng) for _ in range(1200)]
    for actions in scripted[:200]:
        environment.step(actions)

    start = time.perf_counter()
    for actions in scripted:
        environment.step(actions)
        if not environment.agents:
            environment.reset(seed=SEED)
    rate = len(scripted) / (time.perf_counter() - start)
    assert rate > 1000.0, f"only {rate:,.0f} decision-steps/sec"


def test_rgb_array_render_returns_a_frame() -> None:
    """Offscreen rendering yields an (H, W, 3) uint8 frame."""
    environment = ApexMatrixEnv(render_mode="rgb_array")
    environment.reset(seed=SEED)
    try:
        frame = environment.render()
        assert frame is not None
        assert frame.ndim == 3
        assert frame.shape[2] == 3
        assert frame.dtype == np.uint8
    finally:
        environment.close()


def test_render_without_a_mode_is_a_noop() -> None:
    """A headless environment renders nothing rather than opening a window."""
    environment = ApexMatrixEnv()
    environment.reset(seed=SEED)
    assert environment.render() is None


def test_unknown_render_mode_is_rejected() -> None:
    """Constructing with an unsupported render mode fails fast."""
    with pytest.raises(ValueError, match="render_mode"):
        ApexMatrixEnv(render_mode="ascii")


def test_world_access_requires_reset() -> None:
    """Touching world state before reset raises a clear error."""
    with pytest.raises(RuntimeError, match="reset"):
        _ = ApexMatrixEnv().world


def test_packed_raycast_carries_a_true_one_hot_type_block() -> None:
    """The 80-float raycast block is 16 distances then a flattened (16, 4) one-hot.

    The retired ordinal encoding packed the entity class into a single scaled
    float, which fabricated an ordering obstacle < predator < prey < food. This
    asserts the type channel is now strictly zeros and ones.
    """
    world = _sensor_world()
    occluders = collect_occluders(world)
    distances, one_hot = cast_rays(
        world.agents["predator_0"].position,
        0.0,
        occluders,
        exclude_row=occluders.agent_rows["predator_0"],
    )
    packed = obs.pack_raycast(distances, one_hot)

    assert packed.shape == (obs.RAYCAST_DIM,)
    assert obs.RAYCAST_DIM == NUM_BEAMS * (1 + obs.NUM_ENTITY_TYPES)
    np.testing.assert_allclose(packed[:NUM_BEAMS], distances)

    types = packed[NUM_BEAMS:].reshape(NUM_BEAMS, obs.NUM_ENTITY_TYPES)
    np.testing.assert_array_equal(types, one_hot)
    assert set(np.unique(types)).issubset({0.0, 1.0})
    assert set(np.unique(types.sum(axis=1))).issubset({0.0, 1.0})
    assert int(types[0].argmax()) == int(EntityType.PREY) - 1
    assert int(types[8].argmax()) == int(EntityType.OBSTACLE) - 1
    assert types[2].sum() == 0.0


def test_sprinting_velocity_stays_inside_the_observation_bounds() -> None:
    """Above MAX_SPEED the velocity channels stay unsaturated and distinguishable.

    Normalizing by MAX_SPEED clipped every sprinting agent to exactly 1.0, which
    made the sprint action channel invisible in its own effect.
    """
    environment = ApexMatrixEnv(
        num_predators=2, num_prey=0, num_obstacles=0, num_food=0, max_cycles=128
    )
    environment.reset(seed=SEED)
    sprinter = environment.world.agents["predator_0"]
    cruiser = environment.world.agents["predator_1"]
    for agent in (sprinter, cruiser):
        agent.position[:] = (100.0, 100.0)
        agent.velocity[:] = 0.0
        agent.orientation = 0.0

    sprint = np.array([1.0, 0.0, 1.0, -1.0], dtype=np.float32)
    cruise = np.array([1.0, 0.0, -1.0, -1.0], dtype=np.float32)
    observations: dict = {}
    for _ in range(40):
        observations, _, _, _, _ = environment.step(
            {"predator_0": sprint, "predator_1": cruise}
        )

    assert float(np.hypot(*sprinter.velocity)) > obs.MAX_SPEED
    assert float(np.hypot(*cruiser.velocity)) <= obs.MAX_SPEED + 1e-4

    sprint_channels = observations["predator_0"][:2]
    cruise_channels = observations["predator_1"][:2]
    assert np.all(np.abs(sprint_channels) < 1.0)
    assert np.all(np.abs(cruise_channels) < 1.0)
    assert not np.allclose(sprint_channels, cruise_channels)
    assert abs(sprint_channels[0]) > abs(cruise_channels[0])


def test_global_state_matches_its_declared_space(env: ApexMatrixEnv) -> None:
    """state() returns the fixed-width centralized view inside state_space."""
    expected = obs.global_state_dim(len(env.possible_agents))
    assert expected == 9 * len(env.possible_agents) + obs.GLOBAL_DIM
    assert env.state_space.shape == (expected,)

    state = env.state()
    assert state.shape == (expected,)
    assert state.dtype == np.float32
    assert np.isfinite(state).all()
    assert env.state_space.contains(state)
    np.testing.assert_array_equal(state, obs.build_global_state(env.world))

    tail = state[-obs.GLOBAL_DIM :]
    np.testing.assert_allclose(tail, obs.global_signal_vector(env.world), atol=1e-6)


def test_global_state_keeps_its_width_and_identity_when_an_agent_dies() -> None:
    """A dead agent zeroes its kinematics, drops alive, and keeps is_predator.

    Health is checked here too, under the state change rather than at reset: a live
    agent's row carries its own normalized health, so the critic can tell an arena
    with a nearly dead Prey in it from one without. Milestone 3b's 6-float row could
    not, which is half of why its treatment was unobservable.
    """
    environment = ApexMatrixEnv(max_cycles=64)
    environment.reset(seed=SEED)
    environment.world.health[:] = np.linspace(
        13.0, 91.0, len(environment.possible_agents), dtype=np.float32
    )
    before = environment.state()

    roster = list(environment.world.agents)
    assert roster == environment.possible_agents
    row = roster.index("predator_0")
    victim = environment.world.agents["predator_0"]
    victim.alive = False

    after = environment.state()
    assert after.shape == before.shape

    width = obs.GLOBAL_STATE_PER_AGENT
    assert width == 9
    block = after[row * width : (row + 1) * width]
    np.testing.assert_array_equal(block[0:4], np.zeros(4, dtype=np.float32))
    assert block[4] == 0.0
    assert block[5] == 1.0  # Identity survives death; the row is not anonymous.

    survivor = roster.index("prey_0")
    live_block = after[survivor * width : (survivor + 1) * width]
    assert live_block[4] == 1.0
    assert live_block[5] == 0.0
    # Every row carries its own health, and the roster's spread survives the trip:
    # a single shared value would pass a per-row assertion and carry no information.
    health = after[: len(roster) * width].reshape(len(roster), width)[:, 6]
    np.testing.assert_allclose(
        health, environment.world.health / obs.MAX_HEALTH, atol=1e-6
    )
    assert np.unique(health).size == len(roster)
    # Killing the predator did not move anybody else's row. Only the roster block is
    # compared: the global-signal tail legitimately moves, because the living
    # predator fraction is one of the eight signals.
    roster_block = len(roster) * width
    kept = np.ones(roster_block, dtype=bool)
    kept[row * width : (row + 1) * width] = False
    np.testing.assert_array_equal(
        after[:roster_block][kept], before[:roster_block][kept]
    )
    assert after[roster_block + 3] < before[roster_block + 3]


def test_global_state_width_is_stable_across_a_lethal_rollout() -> None:
    """Width is set by possible_agents, so attrition never reshapes the state."""
    environment = ApexMatrixEnv(max_cycles=200)
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    expected = (obs.global_state_dim(len(environment.possible_agents)),)
    for _ in range(60):
        if not environment.agents:
            break
        environment.step(random_actions(environment, rng))
        state = environment.state()
        assert state.shape == expected
        assert environment.state_space.contains(state)


def test_agent_state_is_a_view_onto_the_world_arrays(env: ApexMatrixEnv) -> None:
    """AgentState reads and writes through to the structure-of-arrays world.

    The whole point of keeping AgentState after the SoA rewrite is that
    incidental code -- rewards, rendering, tests -- can keep using in-place
    idioms and have them land in the arrays the physics actually integrates.
    """
    world = env.world
    agent = world.agents["prey_0"]
    row = world.agent_index["prey_0"]

    assert agent.position.base is world.positions
    assert agent.velocity.base is world.velocities

    agent.position[:] = (12.5, 34.5)
    np.testing.assert_array_equal(world.positions[row], (12.5, 34.5))

    world.velocities[row] = (1.0, -2.0)
    np.testing.assert_array_equal(agent.velocity, (1.0, -2.0))

    agent.stamina = 42.0
    agent.orientation = 1.25
    agent.cooldown = 3
    assert world.stamina[row] == pytest.approx(42.0)
    assert world.orientations[row] == pytest.approx(1.25)
    assert int(world.cooldown[row]) == 3

    agent.alive = False
    assert not bool(world.alive[row])
    assert world.team_rows(obs.PREY).tolist() == [
        world.agent_index[f"prey_{index}"] for index in range(1, env.num_prey)
    ]


def test_death_flips_a_flag_and_never_reorders_rows(env: ApexMatrixEnv) -> None:
    """Row order is possible_agents order for the whole episode."""
    world = env.world
    assert world.agent_ids == env.possible_agents
    rows_before = dict(world.agent_index)

    world.agents["prey_2"].alive = False
    world.agents["predator_1"].alive = False

    assert world.agent_index == rows_before
    assert world.positions.shape[0] == len(env.possible_agents)
    assert world.agent_ids == env.possible_agents


def test_an_agent_given_no_action_does_not_move(env: ApexMatrixEnv) -> None:
    """A row with no action supplied neither coasts, drags nor metabolises."""
    world = env.world
    idle = world.agents["prey_7"]
    idle.velocity[:] = (5.0, 5.0)
    idle.stamina = 60.0
    start_position = idle.position.copy()

    actions = {
        agent_id: np.array([1.0, 0.5, 1.0, -1.0], dtype=np.float32)
        for agent_id in env.agents
        if agent_id != "prey_7"
    }
    env.step(actions)

    np.testing.assert_array_equal(idle.position, start_position)
    np.testing.assert_array_equal(idle.velocity, (5.0, 5.0))
    assert idle.stamina == pytest.approx(60.0)


def test_batched_pack_proximity_matches_the_reference_implementation() -> None:
    """The whole-pack encirclement pass agrees with the per-predator builder."""
    environment = ApexMatrixEnv(
        num_predators=5, num_prey=9, max_cycles=1000, identity=NO_IDENTITY
    )
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    for _ in range(12):
        if not environment.agents:
            break
        environment.step(random_actions(environment, rng))

    world = environment.world
    batched = pack_proximity_bonuses(world)
    for agent_id in world.agent_ids:
        agent = world.agents[agent_id]
        reference = pack_proximity_bonus(agent, world)
        if not agent.alive:
            continue
        assert batched[world.agent_index[agent_id]] == pytest.approx(
            reference, abs=1e-6
        )
    # Prey rows carry no encirclement credit at all.
    for row in world.team_rows(obs.PREY, alive_only=False):
        assert batched[row] == 0.0


def test_two_predators_striking_one_prey_split_the_capture_evenly() -> None:
    """Two equal contributors take half a capture each, and the Prey dies once.

    **The load-bearing test of Milestone 3b.** The old rule settled simultaneous
    strikes by row index: the Prey died once, the lower-index Predator took the
    whole reward, and the higher one spent its swing for nothing. Damage removes
    that rule. Both strikes land, each deals half the Prey's health, and each
    Predator is paid ``CAPTURE_REWARD / 2`` and fed ``capture_energy / 2``.

    This is what makes packing pay without paying for proximity: half a capture
    each, but the kill took one decision step instead of the eleven a lone wolf
    needs, so the *rate* rises. Cooperation wins on throughput.

    Everything below is absolute, so the mutations that matter all fail it:

    * pay from ``events.captures`` instead of ``capture_credit`` -- predator_0
      collects 10.0 and predator_1 collects 0.0, and the sum is 10.0 by accident;
      the per-predator assertions catch it.
    * split evenly among strikers rather than by damage -- passes here by
      construction, which is why ``test_the_capture_split_follows_damage_dealt``
      exists with unequal contributions.
    * drop the renormalization and pay each striker a full capture -- the "sums to
      exactly one capture" assertion fails.

    Total captures still equal total deaths, so ``captures/episode`` still means
    kills; the count goes to the largest contributor, which at a dead-even split is
    the lower row.
    """
    environment = ApexMatrixEnv(
        num_predators=2, num_prey=1, num_obstacles=0, num_food=0, max_cycles=32
    )
    environment.reset(seed=SEED)
    world = environment.world
    prey = world.agents["prey_0"]
    prey.position[:] = (100.0, 100.0)
    prey.velocity[:] = 0.0

    for agent_id, x, facing in (
        ("predator_0", 97.0, 0.0),
        ("predator_1", 103.0, np.pi),
    ):
        predator = world.agents[agent_id]
        predator.position[:] = (x, 100.0)
        predator.velocity[:] = 0.0
        predator.orientation = float(facing)

    # Two strikes at strike_damage each must be exactly lethal, or the Prey
    # survives the step and this measures nothing.
    damage = environment.metabolism.strike_damage
    assert 2.0 * damage >= obs.MAX_HEALTH
    for agent_id in ("predator_0", "predator_1"):
        world.agents[agent_id].energy = 10.0

    strike = np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)
    _, rewards, terminations, _, infos = environment.step(
        {
            "predator_0": strike,
            "predator_1": strike,
            "prey_0": np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32),
        }
    )

    deaths = sum(1 for agent_id in ("prey_0",) if not world.agents[agent_id].alive)
    captures = sum(infos[agent_id]["captures"] for agent_id in infos)
    assert deaths == 1
    assert captures == 1
    assert terminations["prey_0"] is True

    # Both landed. Neither swing was wasted, which is the change.
    for agent_id in ("predator_0", "predator_1"):
        assert infos[agent_id]["damage_dealt"] == pytest.approx(
            0.5 * obs.MAX_HEALTH, abs=1e-4
        ), agent_id
        assert infos[agent_id]["capture_credit"] == pytest.approx(
            0.5, abs=1e-6
        ), agent_id
        assert rewards[agent_id] == pytest.approx(
            0.5 * CAPTURE_REWARD + PREDATOR_ENERGY_DECAY, abs=1e-4
        ), agent_id
    # Exactly one capture is paid out in total, however many predators worked on it.
    paid = sum(infos[agent_id]["capture_credit"] for agent_id in infos)
    assert paid == pytest.approx(1.0, abs=1e-6)

    # Energy is split the same way, so eating is shared as well as scoring.
    metabolism = environment.metabolism
    rest_drain = (metabolism.base_drain - metabolism.rest_regen) * FRAME_SKIP * DT
    for agent_id in ("predator_0", "predator_1"):
        assert world.agents[agent_id].energy == pytest.approx(
            10.0 - rest_drain + 0.5 * metabolism.capture_energy, abs=1e-4
        ), agent_id
    assert world.agents["predator_1"].cooldown > 0


def test_two_prey_reaching_one_food_node_leave_one_empty_handed() -> None:
    """Simultaneous grazes on one node are settled by ascending row index.

    The lower-index Prey gets the node and the energy; the other's trigger is
    spent with no reward and no second choice. The node is consumed once.
    """
    environment = ApexMatrixEnv(
        num_predators=0, num_prey=2, num_obstacles=0, num_food=1, max_cycles=32
    )
    environment.reset(seed=SEED)
    world = environment.world
    world.food_positions[0] = (100.0, 100.0)
    world.food_active[:] = True

    # 40 rather than 50: graze_energy rose to 55 in Milestone 3b, so 50 would cap
    # at MAX_ENERGY and the assertion below would read the clamp instead of the
    # refill. test_a_graze_cannot_push_energy_past_the_maximum covers the cap.
    for agent_id, x in (("prey_0", 99.0), ("prey_1", 101.0)):
        prey = world.agents[agent_id]
        prey.position[:] = (x, 100.0)
        prey.velocity[:] = 0.0
        prey.energy = 40.0

    graze = np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)
    _, rewards, _, _, infos = environment.step({"prey_0": graze, "prey_1": graze})

    assert infos["prey_0"]["grazed"] is True
    assert infos["prey_1"]["grazed"] is False
    assert int(np.count_nonzero(world.food_active)) == 0
    # Both Prey are stopped, so both paid one decision step of resting drain.
    # prey_1's trigger bought it nothing but the metabolism still ran: energy is
    # 50 minus exactly that, not 50.
    metabolism = environment.metabolism
    rest_drain = (metabolism.base_drain - metabolism.rest_regen) * FRAME_SKIP * DT
    assert world.agents["prey_0"].energy == pytest.approx(
        40.0 + metabolism.graze_energy - rest_drain, abs=1e-4
    )
    assert world.agents["prey_1"].energy == pytest.approx(40.0 - rest_drain, abs=1e-4)
    assert (
        40.0 + metabolism.graze_energy - rest_drain < obs.MAX_ENERGY
    ), "the refill is capped here, so this reads the clamp and not graze_energy"
    assert rewards["prey_0"] == pytest.approx(PREY_SURVIVAL_REWARD + GRAZING_REWARD)
    assert rewards["prey_1"] == pytest.approx(PREY_SURVIVAL_REWARD)


def test_captures_equal_predation_deaths_and_starvation_is_counted_apart() -> None:
    """Every death is attributed to exactly one cause over a long random rollout.

    The arena is deliberately shrunk to 40m. At the full 200m a random policy
    almost never lines a Prey up inside a 5m, 60 degree strike cone, and a
    rollout with zero captures would assert nothing at all -- hence the
    ``captures > 0`` guard below.

    Milestone 3a added a second way to die, so the old form of this test --
    ``captures == count_nonzero(~alive)`` -- became false the moment anything
    starved (8 captures against 24 deaths). It is not relaxed here but split: the
    two causes are summed separately from ``infos`` and must together account for
    every dead row exactly once. A starvation miscounted as a predation, or a
    death attributed to neither, now fails.
    """
    environment = ApexMatrixEnv(
        num_predators=8,
        num_prey=16,
        identity=NO_IDENTITY,
        num_obstacles=3,
        num_food=6,
        max_cycles=1000,
        arena_size=40.0,
    )
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    captures = 0
    captured = 0
    starved = 0
    for _ in range(300):
        if not environment.agents:
            break
        _, _, _, _, infos = environment.step(random_actions(environment, rng))
        captures += sum(info["captures"] for info in infos.values())
        captured += sum(1 for info in infos.values() if info["captured"])
        starved += sum(1 for info in infos.values() if info["starved"])
    deaths = int(np.count_nonzero(~environment.world.alive))
    assert captures > 0, "the rollout never produced a capture, so it proves nothing"
    assert starved > 0, "nothing starved, so the split is untested"
    # A capture and the victim's own death notice are the same event seen from
    # each side, so they must agree before either can be trusted as a cause.
    assert captures == captured
    assert captured + starved == deaths


@pytest.mark.perf
def test_ninety_six_agents_hold_the_throughput_floor() -> None:
    """Regression guard: median-of-5 at the 96-agent roster clears 400 steps/sec.

    **Track C's design target was 1,000 decision-steps/sec at this roster, and it
    is not met on this hardware.** It is recorded here as unmet rather than
    asserted as passing. The canonical figure is **770** steps/sec, measured on
    this test's own window -- the 400 timed steps below, ~86.9 mean live -- against
    **206** at the pre-Track-C revision on the identical window and the same mean
    live count, a like-for-like speedup of **3.7x**. Both sides use this
    reset-before-each-trial harness, the same seed, and an identical population
    trajectory. Trial spread is ~+/-15% (693, 734, 770, 796, 873 here), so any
    single figure is approximate.

    A second pair, **938 against 222**, is the same comparison with the timed
    window shifted ~100 steps later. It flatters the newer code: by then attrition
    has thinned the roster, so it is no longer 96 agents' worth of work and the
    mean live count has fallen to ~83. It is a variant, not the headline. An
    earlier ~3.3x over a ~274 baseline came from the draining harness described
    below and *understated* the gain, because that harness inflated both revisions
    (262 -> 1,266).

    Four figures exist for this configuration, and they differ by harness and
    window rather than by hardware: **770** (this window, canonical), **938**
    (window shifted 100 steps later), **~620-740** with the roster held near-full
    (~94.8 mean live), and **~1,270** on the old harness that let the roster drain
    -- that last one is not quotable at all. So no single absolute rate is the
    result. Beside the 3.7x stands the broken flatness asserted by
    ``test_agent_steps_per_second_scales_with_population`` -- not any single rate.

    The draining harness is why the spread ever looked like machine noise. A
    harness that only resets when the roster empties lets attrition carry it down
    to ~50 live agents, so its later trials are not measuring 96 agents at all: it
    reported rising rates (941 -> 1,503) for a falling population (83 -> 56 mean
    live), which is the signature of the bug rather than of a fast machine. This
    one resets before every trial, so all five trials replay the identical
    population trajectory (96 alive at reset, ~79 by step 400, mean ~87) and are
    therefore comparable with each other and across runs. Resets are outside the
    timed region. Actions cover the whole roster and are built up front, because
    per-step dict building is harness cost and must not be charged to the
    environment.

    What is asserted is a floor of 400, deliberately far below anything the
    hardware delivers -- 770 leaves it ~1.9x headroom, which is the conservatism
    intended -- so that this catches a genuine regression rather than a bad minute:
    a change that halved throughput would land near 340 and fail, while ordinary
    scheduling noise (~15% here) cannot. Before the structure-of-arrays rewrite
    this configuration ran at 206 steps/sec on this harness -- the ~274 once quoted
    for it was a draining-harness number too -- with agent-steps/sec flat from 12
    agents to 96, the signature of per-agent Python overhead swamping the
    arithmetic. A failure here means something has reintroduced per-agent work
    into the step path.
    """
    trials, steps, floor = 5, 400, 400.0
    environment = ApexMatrixEnv(
        num_predators=32, num_prey=64, max_cycles=100_000, identity=NO_IDENTITY
    )
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    scripted = [
        {
            agent_id: rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
            for agent_id in environment.possible_agents
        }
        for _ in range(steps)
    ]
    for actions in scripted[:150]:
        environment.step(actions)

    rates = []
    for _ in range(trials):
        environment.reset(seed=SEED)
        start = time.perf_counter()
        for actions in scripted:
            environment.step(actions)
        rates.append(steps / (time.perf_counter() - start))

    median = statistics.median(rates)
    assert median > floor, (
        f"median of {trials} trials is only {median:,.0f} decision-steps/sec at 96 "
        f"agents (trials: {', '.join(f'{rate:,.0f}' for rate in rates)})"
    )


@pytest.mark.perf
def test_agent_steps_per_second_scales_with_population() -> None:
    """Throughput per agent must improve with population, not stay flat.

    The absolute rates above can be met by a fast machine hiding a slow
    implementation. This asserts the property the rewrite actually existed to
    buy: work per agent-step falls as the population grows, because the cost is
    in whole-array operations rather than in a Python loop over agents. Before
    the rewrite this ratio was 1.0 (23.5k at 12 agents, 19.8k at 96).
    """

    def agent_steps_per_second(num_predators: int, num_prey: int) -> float:
        environment = ApexMatrixEnv(
            num_predators=num_predators,
            num_prey=num_prey,
            max_cycles=100_000,
            identity=NO_IDENTITY,
        )
        environment.reset(seed=SEED)
        rng = np.random.default_rng(SEED)
        scripted = [
            {
                agent_id: rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
                for agent_id in environment.possible_agents
            }
            for _ in range(400)
        ]
        for actions in scripted[:100]:
            environment.step(actions)
            if not environment.agents:
                environment.reset(seed=SEED)

        live = 0
        start = time.perf_counter()
        for actions in scripted:
            live += len(environment.agents)
            environment.step(actions)
            if not environment.agents:
                environment.reset(seed=SEED)
        return live / (time.perf_counter() - start)

    small = agent_steps_per_second(4, 8)
    large = agent_steps_per_second(32, 64)
    assert large > 2.0 * small, (
        f"agent-steps/sec is flat: {small:,.0f} at 12 agents vs {large:,.0f} at 96. "
        "Per-agent overhead is dominating again."
    )
