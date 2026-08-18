"""Golden-master parity tests guarding the structure-of-arrays physics rewrite.

These values were captured from the array-of-structures implementation that
preceded Track C, by running the exact scripts below against it. They are a
characterization harness, not a specification: their job is to catch a *logic*
inversion introduced by the rewrite -- drag applied before thrust, a clamp on
the wrong axis, a sign flip in the obstacle push-out, the sprint cap applied to
the wrong agents -- not to assert that the two implementations are numerically
identical forever.

Reordering float operations for vectorization changes low-order bits, and this
system is chaotic: trajectories that agree here at step 5 will diverge visibly
by step 500. That is expected and is not a bug. Hence the deliberately short
window and the deliberately tight tolerance. Do not extend the rollout, and do
not loosen ``TOLERANCE`` to make a failure go away -- at 1e-4 over 15 physics
ticks, a failure means the physics changed, and the change is what needs
explaining.

Two scenarios, because one is not enough:

* ``test_scripted_rollout_...`` is the seeded open-field rollout the build
  order asks for. It covers the integrator core -- steering, thrust, drag,
  position update, stamina -- for a full population.
* ``test_contact_physics_...`` hand-places agents against the arena walls and
  inside obstacles, above cruise speed, with the trigger channel held off. The
  open-field rollout never travels far enough to touch a wall or an obstacle in
  five decision steps, so without this scenario the clamp axes, the push-out
  and the per-agent sprint cap would be entirely unguarded.
"""

from __future__ import annotations

import math

import numpy as np

from src.envs.core_env import ACTION_DIM, ApexMatrixEnv

WORLD_SEED = 7
ACTION_SEED = 4242
GOLDEN_STEPS = 5
TOLERANCE = 1e-4

# --- Scenario 1: seeded open-field rollout -----------------------------------

GOLDEN_POSITIONS = np.array(
    [
        123.954865,
        196.114120,
        34.264740,
        121.924171,
        9.667751,
        102.778725,
        182.079636,
        125.436554,
        99.626472,
        50.576847,
        40.247887,
        138.332825,
        74.906090,
        2.590466,
        32.458679,
        54.948463,
        101.863686,
        167.531067,
        148.108337,
        20.730530,
        102.359749,
        171.605896,
        119.645012,
        13.724162,
    ],
    dtype=np.float32,
).reshape(12, 2)

GOLDEN_VELOCITIES = np.array(
    [
        0.217198,
        1.960277,
        2.656931,
        0.198981,
        1.485120,
        -0.532783,
        3.905790,
        1.547155,
        -0.172763,
        -0.808633,
        0.401785,
        2.382306,
        0.820168,
        -1.455207,
        0.910414,
        -0.250870,
        -0.095047,
        -0.221350,
        2.326628,
        0.966166,
        2.674047,
        -2.228484,
        1.563945,
        -0.849021,
    ],
    dtype=np.float32,
).reshape(12, 2)

GOLDEN_STAMINA = np.array(
    [
        96.400000,
        97.000000,
        96.600000,
        96.933333,
        97.000000,
        97.000000,
        96.400000,
        95.800000,
        95.200000,
        95.800000,
        96.400000,
        97.000000,
    ],
    dtype=np.float32,
)

GOLDEN_REWARDS = np.array(
    [
        -0.010000,
        -0.010000,
        -0.010000,
        -0.010000,
        0.050000,
        0.050000,
        0.050000,
        0.050000,
        0.050000,
        0.050000,
        0.050000,
        0.050000,
    ],
    dtype=np.float32,
)

# --- Scenario 2: walls, obstacles and the sprint cap -------------------------

GOLDEN_CONTACT_POSITIONS = np.array(
    [
        1.500000,
        100.754990,
        198.500000,
        100.754990,
        99.245010,
        1.500000,
        99.245010,
        198.500000,
        1.500000,
        56.815922,
        140.019760,
        90.166443,
        142.259201,
        89.484871,
        98.206123,
        96.725052,
        73.659500,
        183.384216,
        72.253494,
        162.497055,
        24.408678,
        60.695393,
        163.454590,
        106.207123,
    ],
    dtype=np.float32,
).reshape(12, 2)

GOLDEN_CONTACT_VELOCITIES = np.array(
    [
        0.000000,
        3.698247,
        0.000000,
        3.698247,
        -3.698247,
        0.000000,
        -3.698247,
        0.000000,
        0.000000,
        7.552742,
        -11.954114,
        -8.427032,
        -8.743538,
        -8.218914,
        6.272609,
        -13.212496,
        6.613213,
        -10.013262,
        14.086389,
        3.935651,
        10.991595,
        4.815063,
        -1.451791,
        14.545295,
    ],
    dtype=np.float32,
).reshape(12, 2)

GOLDEN_CONTACT_STAMINA = np.array(
    [
        97.000000,
        90.000000,
        89.000000,
        82.000000,
        81.000000,
        74.000000,
        73.000000,
        66.000000,
        65.000000,
        58.000000,
        57.000000,
        50.000000,
    ],
    dtype=np.float32,
)


def _scripted_actions(roster: list[str]) -> list[dict]:
    """Return ``GOLDEN_STEPS`` action dicts drawn once from a fixed seed.

    Drawn up front rather than per call, so the script is a fixed input the
    rewrite cannot perturb by changing how often it touches the RNG.
    """
    rng = np.random.default_rng(ACTION_SEED)
    return [
        {
            agent_id: rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
            for agent_id in roster
        }
        for _ in range(GOLDEN_STEPS)
    ]


def _place_for_contact(env: ApexMatrixEnv) -> None:
    """Press agents into walls and obstacles, half of them above cruise speed.

    Rows 0-3 drive straight at the four walls, one per wall, so a clamp applied
    to the wrong axis shows up immediately. Rows 4+ start inside an obstacle at
    15 m/s: odd rows sprint and stay there, even rows are capped back to
    ``MAX_SPEED``, which is what makes the per-agent cap observable.
    """
    world = env.world
    obstacles = world.obstacle_positions
    for row, agent_id in enumerate(env.possible_agents):
        agent = world.agents[agent_id]
        if row < 4:
            x, y, facing = [
                (3.0, 100.0, math.pi),
                (197.0, 100.0, 0.0),
                (100.0, 3.0, -math.pi / 2.0),
                (100.0, 197.0, math.pi / 2.0),
            ][row]
            agent.position[:] = (x, y)
            agent.orientation = facing % (2.0 * math.pi)
            agent.velocity[:] = (math.cos(facing) * 9.0, math.sin(facing) * 9.0)
        else:
            centre = obstacles[(row - 4) % len(obstacles)]
            agent.position[:] = (
                float(centre[0]) + 0.4 * ((row % 3) - 1),
                float(centre[1]) + 0.4 * ((row % 2) - 0.5),
            )
            agent.orientation = (row * 0.7) % (2.0 * math.pi)
            agent.velocity[:] = (
                math.cos(agent.orientation) * 15.0,
                math.sin(agent.orientation) * 15.0,
            )
        agent.stamina = 100.0 - 4.0 * row


def _contact_actions(roster: list[str]) -> dict:
    """Full thrust, alternating steer, sprint on odd rows, triggers held off.

    The trigger channel sits below threshold for everyone so this scenario is
    pure locomotion: no strike may kill an agent and freeze its row mid-script.
    """
    return {
        agent_id: np.array(
            [1.0, 0.6 if row % 2 else -0.6, 1.0 if row % 2 else -1.0, -1.0],
            dtype=np.float32,
        )
        for row, agent_id in enumerate(roster)
    }


def test_scripted_rollout_matches_the_pre_soa_golden_master() -> None:
    """Five scripted steps reproduce the pre-rewrite kinematics and rewards."""
    env = ApexMatrixEnv(max_cycles=1000)
    env.reset(seed=WORLD_SEED)
    roster = list(env.possible_agents)

    rewards: dict[str, float] = {}
    for actions in _scripted_actions(roster):
        live = {
            agent_id: action
            for agent_id, action in actions.items()
            if agent_id in env.agents
        }
        _, rewards, _, _, _ = env.step(live)

    positions = np.stack([env.world.agents[a].position for a in roster])
    velocities = np.stack([env.world.agents[a].velocity for a in roster])
    stamina = np.array([env.world.agents[a].stamina for a in roster])
    reward_vector = np.array([rewards.get(a, 0.0) for a in roster])

    np.testing.assert_allclose(positions, GOLDEN_POSITIONS, atol=TOLERANCE)
    np.testing.assert_allclose(velocities, GOLDEN_VELOCITIES, atol=TOLERANCE)
    np.testing.assert_allclose(stamina, GOLDEN_STAMINA, atol=TOLERANCE)
    np.testing.assert_allclose(reward_vector, GOLDEN_REWARDS, atol=TOLERANCE)


def test_contact_physics_matches_the_pre_soa_golden_master() -> None:
    """Wall clamps, obstacle push-out and the sprint cap survive the rewrite."""
    env = ApexMatrixEnv(max_cycles=1000)
    env.reset(seed=WORLD_SEED)
    roster = list(env.possible_agents)
    _place_for_contact(env)
    actions = _contact_actions(roster)

    for _ in range(GOLDEN_STEPS):
        env.step(dict(actions))

    positions = np.stack([env.world.agents[a].position for a in roster])
    velocities = np.stack([env.world.agents[a].velocity for a in roster])
    stamina = np.array([env.world.agents[a].stamina for a in roster])

    np.testing.assert_allclose(positions, GOLDEN_CONTACT_POSITIONS, atol=TOLERANCE)
    np.testing.assert_allclose(velocities, GOLDEN_CONTACT_VELOCITIES, atol=TOLERANCE)
    np.testing.assert_allclose(stamina, GOLDEN_CONTACT_STAMINA, atol=TOLERANCE)


def test_contact_scenario_actually_exercises_what_it_claims() -> None:
    """Guard the guard: assert the golden contact state is a contact state.

    If a future edit to the scenario stopped agents reaching a wall or
    exceeding cruise speed, the parity test above would still pass while
    silently testing nothing. This pins the properties that make it useful.
    """
    from src.envs.observation import AGENT_RADIUS, ARENA_SIZE, MAX_SPEED

    low, high = AGENT_RADIUS, ARENA_SIZE - AGENT_RADIUS
    on_wall = (GOLDEN_CONTACT_POSITIONS == low) | (GOLDEN_CONTACT_POSITIONS == high)
    assert on_wall[:, 0].any(), "no agent is clamped on the x wall"
    assert on_wall[:, 1].any(), "no agent is clamped on the y wall"

    speeds = np.linalg.norm(GOLDEN_CONTACT_VELOCITIES, axis=1)
    assert (speeds > MAX_SPEED + 1e-3).any(), "no agent is sprinting above cruise"
    assert np.isclose(speeds, MAX_SPEED, atol=1e-3).any(), "no agent is capped"
