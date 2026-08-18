"""Milestone 8: can four Predators sharing one network tell themselves apart?

Nine mechanisms have failed to produce packing and every one of them changed the
world rather than the agents. What has never been touched is that all four Predators
run **one shared network**, so identical policies in identical situations do
identical things and cannot hold complementary roles at the same moment -- which is
what a pack is.

Two groups of tests live here, and they answer different questions:

* **The instrument** -- :class:`~scripts.viewer_behaviour_probe.SlotStats`, which is
  the first accumulator in this project that does not pool the Predator team into one
  mean. Everything Milestone 8.3 reports is read out of it, so a defect in it is a
  defect in the finding rather than in a side table.
* **The channel** -- the identity one-hot itself, the width it moves, the config block
  that records it, and the arena each arm is replayed in.

Every assertion here is verified by the mutation it is supposed to catch, in
``scripts/m8_mutation_audit.py``. A test that survives deletion of the thing it tests
buys false confidence, and this repository has shipped two of those.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.m3d_cost_sweep import BASE_CONFIG, PARAMETERS, write_override
from scripts.viewer_behaviour_probe import (
    SLOT_STATS,
    Probe,
    SlotStats,
    run_episode,
    slot_readings,
)
from src.envs import observation as obs
from src.algorithms.mappo import TrainerConfig
from src.envs.core_env import ApexMatrixEnv
from src.envs.observation import PREDATOR, PREY, IdentityConfig
from src.visualization.run_loader import RunConfigError, resolve_identity_config
from tests import fixtures

# The arenas this project builds above 8 agents per team, and the pre-Milestone-8
# runs, both read as this: the block is present and zeroed rather than absent.
BLIND = IdentityConfig(visible=False)

SPEED = SLOT_STATS.index("slot speed m/s")
STRIKE = SLOT_STATS.index("slot strike rate")
ALLY = SLOT_STATS.index("slot ally gap m")


def _record(slots: SlotStats, slot: int, step: int, speed: float) -> None:
    """Record one step for one slot, varying only the speed channel."""
    slots.record(
        slot=slot,
        step=step,
        values=np.array([speed, 0.0, 10.0, 10.0]),
        valid=np.array([True, True, True, True]),
    )


# --- The instrument -----------------------------------------------------------


def test_a_slot_is_fixed_for_the_episode_and_survives_a_teammates_death() -> None:
    """A slot is an identity, not a rank among the survivors.

    If ``team_slot`` were recomputed over the living subset, Predator 2 would become
    slot 0 the moment slots 0 and 1 starved -- and the one-hot it reads would change
    under its feet mid-episode, so the channel would encode "how many teammates have
    died" rather than "which animal am I". Both teams are checked, because the Prey
    roster is longer and a slot resolved off the world row rather than off the team
    would put Prey 0 at slot 4.
    """
    environment = ApexMatrixEnv(num_predators=4, num_prey=8, max_cycles=8)
    environment.reset(seed=0)
    world = environment.world
    for team, size in ((PREDATOR, 4), (PREY, 8)):
        rows = world.team_rows(team, alive_only=False)
        assert world.team_slot[rows].tolist() == list(range(size))
    third = world.agent_index["predator_2"]
    world.alive[world.agent_index["predator_0"]] = False
    world.alive[world.agent_index["predator_1"]] = False
    assert world.team_rows(PREDATOR).size == 2
    assert int(world.team_slot[third]) == 2
    assert int(world.team_slot[world.agent_index["prey_0"]]) == 0
    environment.close()


def test_the_slot_columns_separate_two_slots_that_behaved_differently() -> None:
    """The reading the whole of M8.3 rests on: a per-slot mean and the spread of them.

    Two slots, one running at 1 m/s for every step of the episode and one at 3, which
    is the signature a chaser and a blocker would leave. A team mean reports 2.0 and
    says nothing; the spread reports 2.0 and is the quantity the milestone is about.
    """
    slots = SlotStats(4)
    for step in range(10):
        _record(slots, 0, step, 1.0)
        _record(slots, 1, step, 3.0)
    slots.close_episode()
    reading = slot_readings(slots)["slot speed m/s"]
    assert reading["per slot"][0] == 1.0
    assert reading["per slot"][1] == 3.0
    assert np.isnan(reading["per slot"][2])
    assert reading["spread"] == 2.0
    assert reading["agent-steps"][:2] == [10.0, 10.0]
    assert reading["agent-steps"][2] == 0.0


def test_an_invalid_statistic_enters_neither_the_sum_nor_its_denominator() -> None:
    """A lone survivor has no ally gap, and zero would read as being in contact.

    The alternative -- a sentinel distance folded into the mean -- is the defect that
    made ``killers per kill`` read 0.60 when its floor is 1: a denominator counting
    events the numerator cannot describe. Here it would make an extinct Predator team
    look like the tightest pack ever measured.
    """
    slots = SlotStats(2)
    slots.record(
        slot=0,
        step=0,
        values=np.array([2.0, 0.0, 5.0, 0.0]),
        valid=np.array([True, True, True, False]),
    )
    slots.close_episode()
    reading = slot_readings(slots)
    assert reading["slot speed m/s"]["per slot"][0] == 2.0
    assert reading["slot ally gap m"]["agent-steps"][0] == 0.0
    assert np.isnan(reading["slot ally gap m"]["per slot"][0])
    assert np.isnan(reading["slot ally gap m"]["spread"])


def test_role_agreement_is_one_for_a_stable_ordering_and_zero_for_a_swapped_one() -> (
    None
):
    """Role stability: does a slot keep its signature, or is the spread resampled?

    The first episode holds slot 0 slower than slot 1 throughout, so the ordering in
    the first half of their overlap is the ordering in the second and the pair agrees.
    The second episode swaps them at the midpoint, which is what a spread that is noise
    resampled each step looks like -- the same between-slot spread, and no role. A
    measure that could not tell those two apart would report the noise as
    differentiation, which is the failure mode M8.3 exists to rule out.
    """
    stable = SlotStats(2)
    for step in range(10):
        _record(stable, 0, step, 1.0)
        _record(stable, 1, step, 3.0)
    stable.close_episode()
    reading = slot_readings(stable)["slot speed m/s"]
    assert reading["role pairs"] == 1.0
    assert reading["role agreement"] == 1.0

    swapped = SlotStats(2)
    for step in range(10):
        _record(swapped, 0, step, 1.0 if step < 5 else 5.0)
        _record(swapped, 1, step, 3.0 if step < 5 else 1.0)
    swapped.close_episode()
    flipped = slot_readings(swapped)["slot speed m/s"]
    assert flipped["role pairs"] == 1.0
    assert flipped["role agreement"] == 0.0
    # And the trap this test exists for: both episodes leave a between-slot spread, so
    # the spread column alone reports differentiation in both. Only the stability
    # reading separates a slot that held a role from two slots trading places.
    assert flipped["spread"] == 1.0
    assert reading["spread"] == 2.0


def test_a_pair_whose_overlap_is_one_step_is_not_a_role_observation() -> None:
    """One step cannot be split into two halves, so it is dropped rather than counted.

    A pair alive together for a single step would otherwise contribute an agreement of
    1.0 by construction -- the same half compared with itself -- and ~3.3 of 4
    Predators starve per episode here, so those pairs are common enough to carry the
    column on their own.
    """
    slots = SlotStats(2)
    _record(slots, 0, 0, 1.0)
    _record(slots, 1, 0, 3.0)
    _record(slots, 1, 1, 3.0)
    slots.close_episode()
    assert slot_readings(slots)["slot speed m/s"]["role pairs"] == 0.0
    assert np.isnan(slot_readings(slots)["slot speed m/s"]["role agreement"])


def test_the_slot_share_of_variance_separates_the_slot_from_the_episode() -> None:
    """Whether the variation across cells belongs to the slot or to the episode.

    Two episodes. In the first pair of cells only the slot varies, so the slot explains
    all of it; in the second only the episode varies, and the slot explains none. Both
    are computed from the same three pooled moments, which is what lets the figure
    survive being added across seeds -- a variance taken per seed and averaged does
    not.
    """
    by_slot = SlotStats(2)
    for episode in range(2):
        for step in range(4):
            _record(by_slot, 0, step, 1.0)
            _record(by_slot, 1, step, 3.0)
        by_slot.close_episode()
    assert slot_readings(by_slot)["slot speed m/s"]["cells"] == 4.0
    assert slot_readings(by_slot)["slot speed m/s"]["slot share of variance"] == 1.0

    by_episode = SlotStats(2)
    for episode, speed in enumerate((1.0, 3.0)):
        for step in range(4):
            _record(by_episode, 0, step, speed)
            _record(by_episode, 1, step, speed)
        by_episode.close_episode()
    share = slot_readings(by_episode)["slot speed m/s"]["slot share of variance"]
    assert abs(share) < 1e-12


def test_pooling_slot_statistics_over_seeds_is_addition_not_a_mean_of_means() -> None:
    """Three seeds contribute unequal samples, so the pool has to be a sum.

    ``merged`` adds every counter, so a seed whose Predators lived twice as long
    carries twice the weight in the pooled mean -- which is the same convention
    ``probe_counts`` uses and for the same reason. A mean of per-seed means would
    silently reweight them, and the seeds here differ in live steps by more than 2x.
    """
    long_seed = SlotStats(2)
    for step in range(8):
        _record(long_seed, 0, step, 1.0)
    long_seed.close_episode()
    short_seed = SlotStats(2)
    for step in range(2):
        _record(short_seed, 0, step, 5.0)
    short_seed.close_episode()

    pooled = SlotStats.merged([long_seed, short_seed])
    reading = slot_readings(pooled)["slot speed m/s"]
    assert reading["agent-steps"][0] == 10.0
    # (8 * 1 + 2 * 5) / 10 = 1.8, against the mean of means 3.0.
    assert reading["per slot"][0] == 1.8
    assert reading["cells"] == 2.0


def test_the_spawn_floor_reads_step_zero_and_nothing_else() -> None:
    """The position control is the spread before any action has had an effect.

    Step 0 is the spawn geometry: positions drawn i.i.d. per roster row, which is what
    makes the reading a floor rather than a treatment. If it leaked later steps it
    would be a second copy of the behavioural column and would control for nothing.
    """
    slots = SlotStats(2)
    slots.record(
        slot=0,
        step=0,
        values=np.array([0.0, 0.0, 40.0, 30.0]),
        valid=np.array([True, True, True, True]),
    )
    for step in range(1, 6):
        slots.record(
            slot=0,
            step=step,
            values=np.array([2.0, 0.0, 5.0, 5.0]),
            valid=np.array([True, True, True, True]),
        )
    slots.close_episode()
    reading = slot_readings(slots)
    assert reading["slot prey gap m"]["spawn per slot"][0] == 40.0
    assert reading["slot ally gap m"]["spawn per slot"][0] == 30.0
    assert reading["slot prey gap m"]["per slot"][0] < 40.0


def test_the_probe_records_one_slot_reading_per_live_predator_step() -> None:
    """The instrument agrees with two denominators it does not share any code with.

    ``triggers.live_steps`` is indexed by a slot resolved from ``possible_agents`` in
    ``run_episode``; the slot columns are indexed by ``world.team_slot``. The two are
    built independently and must agree slot for slot -- an off-by-one in either would
    attribute every reading to the wrong animal, which is invisible in any pooled
    column. ``predator_energy`` is the third: it is extended once per live Predator per
    step, so it fixes the total.

    The strike channel is checked against the arena rather than against itself. Every
    ``firing and ready`` pull resolves at a swing price of 0.0 -- ``run_episode``
    asserts that separately -- so the per-slot strike sum must equal the attempts the
    arena recorded.
    """
    environment = ApexMatrixEnv(
        num_predators=4, num_prey=6, num_obstacles=0, num_food=4, max_cycles=40
    )
    probe = Probe(4, 6)
    rng = np.random.default_rng(0)
    for seed in (0, 1):
        run_episode(environment, probe, None, seed, rng, sample=True)
    environment.close()

    live = probe.slots.count[SPEED]
    assert live.tolist() == probe.triggers.live_steps.tolist()
    assert float(live.sum()) == float(len(probe.predator_energy))
    assert float(probe.slots.total[STRIKE].sum()) == float(
        probe.triggers.attempts.sum()
    )
    assert probe.slots.count[ALLY].sum() > 0.0
    # Two episodes, four slots, and every slot lived long enough to leave a cell.
    assert slot_readings(probe.slots)["slot speed m/s"]["cells"] == 8.0


# --- The channel --------------------------------------------------------------


def test_the_identity_block_is_a_one_hot_of_the_agents_own_team_slot() -> None:
    """One 1.0 per agent, at its slot within its OWN team, and zeros everywhere else.

    Team-relative rather than roster-relative, which is what makes 8 floats enough for a
    12 agent roster: predator_2 and prey_2 both read a 1.0 in column 2. A roster-wide
    one-hot would need 12 floats to say less -- an agent already knows which team it is
    on from every other channel in the vector, and a Predator has no use for a code that
    distinguishes it from a Prey.

    A one-hot and not a scaled index: a normalized slot number would assert
    predator_0 < predator_1 < predator_2, an ordering that does not exist, which is the
    defect the ordinal entity codes were removed for.
    """
    environment = ApexMatrixEnv(num_predators=4, num_prey=8, max_cycles=8)
    observations, _ = environment.reset(seed=0)
    world = environment.world
    for agent_id, vector in observations.items():
        # Sliced to the block's own width rather than to the end of the vector: the
        # identity one-hot stopped being the last block when Milestone 9 appended three
        # reproduction floats after it, and a tail slice would fold those into the
        # one-hot it is asserting.
        block = vector[obs.IDENTITY_START : obs.IDENTITY_START + obs.IDENTITY_DIM]
        assert block.size == obs.IDENTITY_DIM
        assert block.sum() == 1.0
        assert int(np.argmax(block)) == int(
            world.team_slot[world.agent_index[agent_id]]
        )
        assert set(np.unique(block).tolist()) <= {0.0, 1.0}
    assert int(np.argmax(observations["predator_2"][obs.IDENTITY_START :])) == 2
    assert int(np.argmax(observations["prey_2"][obs.IDENTITY_START :])) == 2
    environment.close()


def test_both_observation_paths_write_the_same_identity_block() -> None:
    """The channel is in the batched pass and in the reference builder, identically.

    A channel added to one path and not the other is a class of defect this project
    has already paid for, and the general parity test catches it only on the arenas it
    runs in. This is the block-specific version, checked after a rollout so the two
    paths are compared under attrition rather than at reset.
    """
    environment = ApexMatrixEnv(num_predators=4, num_prey=8, max_cycles=200)
    environment.reset(seed=3)
    rng = np.random.default_rng(3)
    world = environment.world
    for _ in range(20):
        if not environment.agents:
            break
        environment.step(
            {
                agent_id: rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
                for agent_id in environment.agents
            }
        )
    batched = obs.build_observations(world, list(environment.agents))
    for agent_id in environment.agents:
        reference = obs.build_observation(agent_id, world)
        assert np.array_equal(
            reference[obs.IDENTITY_START :], batched[agent_id][obs.IDENTITY_START :]
        ), agent_id
    environment.close()


def test_two_teammates_with_swapped_states_now_differ_by_exactly_the_identity() -> None:
    """The premise of the whole milestone, measured rather than argued.

    Swap two Predators' entire physical state -- position, velocity, facing, stamina,
    health, energy, cooldown, time since struck. The *set* of animals in the arena is
    unchanged, so every distance, bearing, beam and global signal that predator_0 now
    reads is exactly what predator_1 read before the swap. Measured: **2** floats of the
    144 differ, and both are identity cells. Before Milestone 8.1 the answer was **0**,
    which is the finding the milestone exists to act on -- two Predators in each other's
    situation were the same input to the same network and therefore the same action, so
    a chaser and a blocker were not representable at all.

    The critic is the other half of that premise and it is checked here rather
    than assumed: ``build_global_state`` lays the roster out in fixed slot order, so the
    swap moves cells of it. It does -- 10 of them -- which is what "identity is already
    implicit in the critic, so the critic needs no change" means. The value function
    could distinguish these two arenas all along while no actor could.
    """
    environment = ApexMatrixEnv(num_predators=4, num_prey=8, max_cycles=64)
    environment.reset(seed=0)
    world = environment.world
    rng = np.random.default_rng(0)
    for array, low, high in (
        (world.velocities, -6.0, 6.0),
        (world.health, 20.0, 100.0),
        (world.energy, 20.0, 100.0),
        (world.stamina, 20.0, 100.0),
    ):
        array[:] = rng.uniform(low, high, size=array.shape).astype(np.float32)
    agents = list(environment.agents)
    left = world.agent_index["predator_0"]
    right = world.agent_index["predator_1"]

    before = obs.build_observations(world, agents)
    reference_before = obs.build_observation("predator_1", world).copy()
    state_before = obs.build_global_state(world).copy()
    for array in (
        world.positions,
        world.velocities,
        world.orientations,
        world.stamina,
        world.health,
        world.energy,
        world.cooldown,
        world.steps_since_struck,
    ):
        array[[left, right]] = array[[right, left]]
    after = obs.build_observations(world, agents)
    reference_after = obs.build_observation("predator_0", world)

    for moved in (
        np.flatnonzero(after["predator_0"] != before["predator_1"]),
        np.flatnonzero(reference_after != reference_before),
    ):
        assert moved.tolist() == [obs.IDENTITY_START, obs.IDENTITY_START + 1]
    assert np.flatnonzero(state_before != obs.build_global_state(world)).size > 0
    environment.close()


def test_a_team_larger_than_the_one_hot_is_refused_at_construction() -> None:
    """Refused loudly, because every quiet alternative is a silent corruption.

    A team of 16 in an 8-wide one-hot has no acceptable reading: wrapping makes two
    animals the same animal, clipping makes eight of them the same animal, and an
    all-zero block hands an agent no identity in the channel whose only purpose is to
    identify it. All three would leave every column computable and every test green,
    which is exactly the failure mode this milestone is most exposed to.

    The boundary is legal at the boundary itself -- 8 Prey is the shipped roster -- and
    the message names the way out, because the arenas that hit this are real: the
    observation-parity check runs at 32+64 and the HUD tests at 48+96.
    """
    ApexMatrixEnv(num_predators=8, num_prey=8, max_cycles=8).reset(seed=0)
    for predators, prey in ((9, 8), (4, 16)):
        with pytest.raises(ValueError, match="identity one-hot is 8 wide"):
            ApexMatrixEnv(num_predators=predators, num_prey=prey, max_cycles=8).reset(
                seed=0
            )
    # The same rosters build without the channel, which is what those arenas declare.
    environment = ApexMatrixEnv(
        num_predators=4, num_prey=16, max_cycles=8, identity=BLIND
    )
    observations, _ = environment.reset(seed=0)
    assert observations["prey_15"].shape == (obs.OBS_DIM,)
    assert not observations["prey_15"][obs.IDENTITY_START :].any()
    environment.close()


def test_an_invisible_identity_block_is_zeroed_and_the_width_is_unchanged() -> None:
    """``visible=False`` is a zeroed block and not a narrower vector, by design.

    The observation width is not a config field, so there is no setting of this block
    that reproduces the 136-wide arena every run through Milestone 7 trained in. Reading
    ``visible=False`` as "this is the pre-Milestone-8 observation" would be wrong by
    exactly eight floats, and the guard that actually refuses those runs is
    ``_check_widths``. Both halves are asserted here: the block is zeros, and the vector
    is still ``OBS_DIM`` wide in both paths.
    """
    environment = ApexMatrixEnv(
        num_predators=4, num_prey=8, max_cycles=8, identity=BLIND
    )
    observations, _ = environment.reset(seed=1)
    world = environment.world
    for agent_id, vector in observations.items():
        assert vector.shape == (obs.OBS_DIM,)
        assert not vector[obs.IDENTITY_START :].any(), agent_id
        # The identity block only, and exactly. The rest of the vector is held together
        # by ``test_batched_observations_match_the_reference_implementation``, which
        # carries the tolerance each block's own arithmetic supports -- a whole-vector
        # equality here would be asserting bit-identical raycast distances, which the
        # two paths do not promise and do not deliver.
        reference = obs.build_observation(agent_id, world)
        assert reference.shape == (obs.OBS_DIM,)
        assert np.array_equal(
            reference[obs.IDENTITY_START :], vector[obs.IDENTITY_START :]
        ), agent_id
    assert environment.observation_space("predator_0").shape == (obs.OBS_DIM,)
    environment.close()


# --- What the plumbing must refuse --------------------------------------------


def test_an_absent_identity_block_is_a_run_that_had_no_identity_channel(
    tmp_path: Path,
) -> None:
    """The absence resolves to ``visible=False``, which is NOT the shipped default.

    Traits and carcass default an absence to their own defaults, because there was one
    arena before each and the defaults are it. Identity cannot borrow that argument: its
    default is ``visible=True``, so defaulting the absence would describe every run in
    ``runs/`` as an identity arm and the reference column of this milestone would be the
    treatment. What an absence does describe, with one candidate, is a run that trained
    with no identity channel.

    An incomplete block is refused, exactly as the other two are, and with one field the
    only reachable form of "incomplete" is a **misspelled key** -- ``_config_section``
    treats an empty section as absent, so ``identity: {}`` cannot be told from a
    pre-Milestone-8 run and is not claimed to be. The typo is the case that matters
    anyway: a run whose config says ``visibl: false`` trained *with* the channel while
    recording that it did not, which is an arm filed as its own control.
    """
    import json

    for run in (fixtures.arm("m6_intent"), fixtures.arm("m7_carcass_lean")):
        directory = Path(run)
        if (directory / "summary.json").is_file():
            assert resolve_identity_config(directory) == BLIND, run
            assert IdentityConfig() != BLIND

    absent = tmp_path / "absent"
    absent.mkdir()
    (absent / "summary.json").write_text(
        json.dumps({"config": {"env": {"arena_size": 80.0}}}), encoding="utf-8"
    )
    assert resolve_identity_config(absent) == BLIND

    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "summary.json").write_text(
        json.dumps({"config": {"identity": {"visibl": False}}}), encoding="utf-8"
    )
    with pytest.raises(RunConfigError, match="incomplete identity block"):
        resolve_identity_config(partial)
    with pytest.raises(RunConfigError, match="visible"):
        resolve_identity_config(partial)
    # And an empty section, which is the case this guard cannot see: it reads as absent.
    # Stated rather than asserted away, because a reader would otherwise assume the
    # refusal covers it.
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "summary.json").write_text(
        json.dumps({"config": {"identity": {}}}), encoding="utf-8"
    )
    assert resolve_identity_config(empty) == BLIND

    seen = tmp_path / "seen"
    seen.mkdir()
    (seen / "summary.json").write_text(
        json.dumps({"config": {"identity": {"visible": True}}}), encoding="utf-8"
    )
    assert resolve_identity_config(seen) == IdentityConfig()


def test_every_pre_milestone_8_checkpoint_is_now_refused_by_name() -> None:
    """The two arms the frozen column came from can no longer be read at all.

    Not a hypothetical: the actual checkpoints on disk, refused by
    ``run_loader._check_widths`` with a message naming both widths. This is the cost of
    M8.1 stated as a test, and it is why ``scripts/m8_freeze.py`` ran first.
    """
    from src.visualization.run_loader import load_team_policies

    runs = [fixtures.arm("m6_intent"), fixtures.arm("m7_carcass_lean")]
    # Both are committed fixtures, so both are checked every time.
    for run in runs:
        with pytest.raises(RunConfigError, match="136-wide observation"):
            load_team_policies(run)
        with pytest.raises(RunConfigError, match=f"this build uses {obs.OBS_DIM}"):
            load_team_policies(run)


def test_the_frozen_milestone_7_column_predates_the_width_change() -> None:
    """The frozen module and this build disagree about the width by exactly the channel.

    The disagreement is the module's reason for existing, and the *size* of it is the
    check worth having: 144 - 136 was ``IDENTITY_DIM``, and Milestone 9 then widened the
    vector a second time, so the gap this build must show is ``IDENTITY_DIM`` plus
    Milestone 9's own two contributions -- a sixth field on each of the eight neighbour
    slots, and three appended reproduction floats. A **third** widening slipped in
    beside those would fail here rather than quietly reusing a reference column measured
    in a different arena. The instrument constants are asserted separately by
    ``m8_identity_report.check_frozen``.

    The frozen arms are therefore two milestones unrepeatable rather than one, and the
    fields-per-neighbour assertion says so: it used to require agreement with this build
    and now requires a difference of exactly one, which is the sex field.
    """
    from scripts.m8_frozen_m7 import FROZEN
    from scripts.m8_identity_report import M9_WIDENING

    assert FROZEN["observation width"] == 136
    assert FROZEN["fields per neighbour"] == obs.NEIGHBOR_FIELDS - 1
    assert M9_WIDENING == 2 * obs.NEIGHBORS_PER_TEAM + obs.REPRO_DIM
    assert FROZEN["observation width"] + obs.IDENTITY_DIM + M9_WIDENING == obs.OBS_DIM
    assert sorted(FROZEN["arms"]) == ["carcass_lean", "intent"]


def test_the_committed_default_carries_no_identity_block(tmp_path: Path) -> None:
    """``configs/default.yaml`` must not gain one, and the loader must still read one.

    The committed default is the arena every reported figure was measured in, and no
    experiment's config file is edited to run an arm -- the sweep generates one. So the
    block stays absent there and loads as the shipped default, which for identity means
    the committed default arena is 144 wide and **visible**. A typo in the key is
    refused rather than defaulted, because a silently ignored ``visibl: false`` is
    an arm that trained as the treatment while its own config claims the control.
    """
    import yaml

    raw = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    assert "identity" not in raw
    assert TrainerConfig.load(BASE_CONFIG).identity == IdentityConfig()
    assert TrainerConfig.load(BASE_CONFIG).identity.visible is True

    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump({"identity": {"visible": False}}), "utf-8")
    assert TrainerConfig.load(path).identity == BLIND

    typo = tmp_path / "typo.yaml"
    typo.write_text(yaml.safe_dump({"identity": {"visibl": False}}), "utf-8")
    with pytest.raises(ValueError, match="unknown IdentityConfig keys"):
        TrainerConfig.load(typo)


def test_the_identity_arms_differ_from_their_baselines_in_one_block(
    tmp_path: Path,
) -> None:
    """The one-variable claim, checked from the registry instead of asserted in prose.

    ``runs/m8_identity`` is compared with ``runs/m6_intent`` and ``runs/m8_identity_
    carcass`` with ``runs/m7_carcass_lean``, and nothing else. Each pair must agree on
    every block but ``identity``: same arena, same metabolism, same PPO settings,
    same traits, same budget, and -- for the second pair -- the same carcass rule,
    which is the field the registry moves precisely so that it *matches* rather than
    differs. A level that quietly moved a second thing fails here rather than in a table
    three hours later. It reads nothing from ``runs/``, so it holds on a clean clone.
    """
    identity = PARAMETERS["identity"]
    intent = PARAMETERS["intent"]
    carcass = PARAMETERS["carcass"]
    baselines = {
        "identity": TrainerConfig.load(
            write_override(
                intent.fields_moved,
                intent.levels[intent.default_index],
                tmp_path / "m6_intent.yaml",
            )
        ),
        "identity_carcass": TrainerConfig.load(
            write_override(
                carcass.fields_moved, (True, 0.0), tmp_path / "m7_carcass_lean.yaml"
            )
        ),
    }
    for values in identity.levels:
        tag = identity.tag(values)
        arm = TrainerConfig.load(
            write_override(identity.fields_moved, values, tmp_path / f"m8_{tag}.yaml")
        )
        assert arm.identity == IdentityConfig(visible=True), tag
        assert baselines[tag].identity == IdentityConfig(), tag
        # The baselines were trained before the block existed, so their generated config
        # carries today's default -- which is why the comparison is made with identity
        # neutralised on both sides and the arm's own block asserted above.
        assert replace(arm, identity=BLIND) == replace(
            baselines[tag], identity=BLIND
        ), tag


def test_the_identity_channel_reaches_the_arena_and_the_run_records_it(
    tmp_path: Path,
) -> None:
    """A trainer given the block must hand it to the arena **and** write it down.

    The silent failure this exists for is the one Milestone 7 caught by mutation: an
    arm trained with a mechanism the policy never experienced has not tested it. If
    ``MAPPOTrainer`` accepted an ``identity`` block and built the
    arena without it, both Milestone 8 arms would train blind, every column would agree
    with the frozen baseline, and nothing in the output would say so -- the run's own
    config would even record the treatment it never ran.

    Both halves on one tiny run: the arena the trainer built holds the block, and
    ``resolve_identity_config`` reads it back out of the checkpoint the run saved. The
    second half is what every report depends on, because a report replays a policy in
    the arena the run recorded rather than the one it was asked for. Checked with
    ``visible=False``, which is the value the shipped default would mask.
    """
    from src.algorithms.mappo import MAPPOTrainer

    config = TrainerConfig.load(BASE_CONFIG)
    config.env.num_predators = 2
    config.env.num_prey = 3
    config.env.num_obstacles = 0
    config.env.num_food = 2
    config.env.max_cycles = 8
    config.training.iterations = 1
    config.training.episodes_per_iteration = 1
    config.training.baseline_episodes = 1
    config.training.eval_episodes = 1
    config.ppo.minibatches = 2
    config.ppo.epochs = 1
    config.training.experiment = "m8_wiring"
    config.training.runs_root = str(tmp_path)
    config.identity = BLIND

    trainer = MAPPOTrainer(config)
    assert trainer.env.identity == BLIND
    assert trainer.env.identity is config.identity
    trainer.train()
    trainer.save_checkpoint()
    assert resolve_identity_config(trainer.run_dir) == BLIND
    # And the arena really carried it: an invisible block leaves the observation the
    # policy trained on zeroed in its last eight floats.
    observations, _ = trainer.env.reset(seed=0)
    assert not observations["predator_0"][obs.IDENTITY_START :].any()


def test_the_probe_replays_each_arm_in_its_own_identity_setting(tmp_path: Path) -> None:
    """``build_env`` resolves a fourth block now, and this is the M7 hole one on.

    Mutation testing at Milestone 7 found ``carcass=resolve_carcass_config(run)`` was
    untested: replacing it with ``carcass=None`` left 307 tests green while the probe
    measured every arm under the wrong reward rule, and the report completed at exit 0
    with both discriminator clauses firing. ``identity`` is the same line in the same
    function one milestone later, and the same mutation would replay every arm **with**
    the channel -- including the pre-M8 controls the width cross-check depends on.

    Pinned on a run whose block differs from the shipped default, which is the only way
    such an assertion can fail. The synthetic run is built here rather than read from
    ``runs/``, so this holds on a clean clone; the arms on disk are checked too when
    they exist, in both directions.
    """
    import json

    from scripts.viewer_behaviour_probe import build_env

    blind = tmp_path / "blind"
    blind.mkdir()
    (blind / "summary.json").write_text(
        json.dumps(
            {
                "config": {
                    "env": {
                        "num_predators": 4,
                        "num_prey": 8,
                        "num_obstacles": 0,
                        "num_food": 4,
                        "max_cycles": 20,
                        "arena_size": 80.0,
                    },
                    "metabolism": _shipped_metabolism(),
                    "identity": {"visible": False},
                }
            }
        ),
        encoding="utf-8",
    )
    environment = build_env(str(blind))
    assert environment.identity == BLIND
    observations, _ = environment.reset(seed=0)
    assert not observations["predator_0"][obs.IDENTITY_START :].any()
    environment.close()

    for run, expected in (
        (fixtures.arm("m6_intent"), BLIND),
        (fixtures.arm("m7_carcass_lean"), BLIND),
    ):
        if not Path(run, "summary.json").is_file():
            continue
        environment = build_env(run)
        assert environment.identity == expected, run
        environment.close()


def _shipped_metabolism() -> dict:
    """Return every metabolism field, which ``resolve_metabolism_config`` insists on."""
    from dataclasses import asdict

    from src.envs.core_env import MetabolismConfig

    return asdict(MetabolismConfig())


# --- What the report itself must refuse ---------------------------------------


def test_the_frozen_check_refuses_a_change_in_the_instrument() -> None:
    """A reference column measured with another instrument is a different quantity.

    The frozen arms were measured at another observation width -- that is the point of
    them -- but they must have been measured with the same radius, the same wide-spread
    threshold, the same layouts and the same number of control draws. This project has
    twice published a figure whose definition had moved under its name, on
    ``killers per kill`` and on ``P(fire | prey in wedge)``, and neither was visible in
    any other column.

    The width gap is checked as arithmetic rather than two literals: a second widening
    landing beside the identity one would leave the gap larger than ``IDENTITY_DIM`` and
    must fail rather than quietly reuse a reference column from a different arena.
    """
    from scripts.m8_frozen_m7 import FROZEN
    from scripts.m8_identity_report import check_frozen

    check_frozen(FROZEN)
    for key, value in (
        ("encircle radius", FROZEN["encircle radius"] + 1.0),
        ("wide spread deg", 80.0),
        ("eval layouts", FROZEN["eval layouts"] - 1),
        ("control draws", FROZEN["control draws"] + 1),
        ("observation width", FROZEN["observation width"] - 8),
    ):
        doctored = dict(FROZEN)
        doctored[key] = value
        with pytest.raises(AssertionError):
            check_frozen(doctored)


def test_the_identity_relabelling_covers_every_slot_the_arena_builds() -> None:
    """M8.2 relabels into the identity columns, once per slot that actually exists.

    The block is 8 wide because the Prey team is 8; asking what the network would do as
    predator 6 is asking about an agent the arena never builds, and folding it into the
    pairwise mean would dilute the reading with columns no policy has ever seen set.

    Each variant must be a one-hot and the columns written must be the identity block,
    nothing else -- writing into the global signals instead would measure the network's
    sensitivity to the time of day and call it identity.
    """
    from scripts.m8_identity_report import identity_spreads

    columns, variants = identity_spreads(4)["identity"]
    assert columns.tolist() == list(
        range(obs.IDENTITY_START, obs.IDENTITY_START + obs.IDENTITY_DIM)
    )
    # And it stops there. Milestone 9 appended three reproduction floats after the
    # identity block, so relabelling to the end of the vector would now overwrite an
    # agent's own sex and pregnancy and report the network's sensitivity to THOSE as
    # identity sensitivity.
    assert obs.OBS_DIM > obs.IDENTITY_START + obs.IDENTITY_DIM
    assert len(variants) == 4
    for slot, variant in enumerate(variants):
        assert variant.shape == (obs.IDENTITY_DIM,)
        assert variant.sum() == 1.0
        assert int(np.argmax(variant)) == slot
    assert len(identity_spreads(2)["identity"][1]) == 2


def test_the_premise_report_asserts_rather_than_prints() -> None:
    """The Milestone 7 near-miss was a guard that printed where it should have raised.

    ``control_cross_check`` asserted one direction and only printed the other, so its
    own output read "0 of 15 columns differ" inside a sentence saying they must not. The
    premise reader has two invariants of the same kind and both raise: a float moving
    outside the identity block would mean something in the observation depends on a row
    index rather than on the world, and a centralized state that did *not* move under a
    slot swap would falsify the claim that the critic needs no change.
    """
    from scripts.m8_identity_report import premise, print_premise

    reading = premise()
    assert reading["observation floats moved"] == 2.0
    assert reading["of them in the identity block"] == 2.0
    assert reading["outside the identity block"] == 0.0
    assert reading["critic cells moved"] > 0.0
    assert reading["observation width"] == float(obs.OBS_DIM)
    print_premise(reading)

    leaked = dict(reading, **{"outside the identity block": 1.0})
    with pytest.raises(AssertionError, match="outside the identity block"):
        print_premise(leaked)
    blind_critic = dict(reading, **{"critic cells moved": 0.0})
    with pytest.raises(AssertionError, match="implicit in the critic"):
        print_premise(blind_critic)


# --- What the M8.6 remediation added -----------------------------------------


def _specialised(slots: SlotStats, roles: tuple[int, ...], noise: float = 0.0) -> None:
    """Record twelve episodes of a perfectly specialised team into ``slots``.

    ``roles`` names the slots that chase; the rest block. A chaser pulls the trigger on
    almost every step and a blocker almost never, which is a division of labour a
    per-slot statistic must see and a team mean cannot.
    """
    rng = np.random.default_rng(0)
    for episode in range(12):
        for step in range(10):
            for slot in range(slots.slots):
                rate = 0.9 if slot in roles else 0.1
                rate += noise * float(rng.normal())
                slots.record(
                    slot=slot,
                    step=step + 10 * episode,
                    values=np.array([3.0, rate, 10.0, 10.0]),
                    valid=np.array([True, True, True, True]),
                )
        slots.close_episode()


def test_pooling_three_seeds_cancels_a_perfect_specialisation() -> None:
    """The defect that reversed Milestone 8's differentiation finding, in one test.

    Three seeds are three independently trained policies and nothing makes slot 2 the
    blocker in all of them. Pool the per-(episode, slot) cells across them and a
    *between*-slot difference lands in the within-slot term: a hand-written, perfectly
    specialised chaser/blocker run three times with the slot-to-role map permuted reads
    ~0.9997 per seed and ~0.11 pooled. The report printed the pooled figure against a
    control, called it a lower bound, and concluded there was no differentiation.

    So the pooled figure is asserted to be **smaller than every seed that produced
    it**, which is the property that makes it unreadable, and the per-seed ones are
    asserted to be what they are. Nothing here depends on a trained arm.
    """
    seeds = []
    for roles in ((0, 1), (1, 2), (2, 3)):
        slots = SlotStats(4)
        _specialised(slots, roles, noise=0.01)
        seeds.append(slots)
    per_seed = [
        slot_readings(slots)["slot strike rate"]["slot share of variance"]
        for slots in seeds
    ]
    pooled = slot_readings(SlotStats.merged(seeds))["slot strike rate"][
        "slot share of variance"
    ]
    for value in per_seed:
        assert value > 0.99, per_seed
        assert pooled < value / 5.0, (pooled, per_seed)
    assert pooled < 0.2, pooled
    # And the cell counts are what the matched control has to match: 12 episodes x 4
    # slots per seed, three times that pooled.
    assert [slot_readings(slots)["slot strike rate"]["cells"] for slots in seeds] == [
        48.0,
        48.0,
        48.0,
    ]
    assert slot_readings(SlotStats.merged(seeds))["slot strike rate"]["cells"] == 144.0


def _synthetic_level(noise: float = 0.01) -> dict:
    """Return a report level for a perfectly specialised team, three permuted seeds."""
    seeds = []
    for roles in ((0, 1), (1, 2), (2, 3)):
        slots = SlotStats(4)
        _specialised(slots, roles, noise=noise)
        seeds.append(slots)
    return {
        "slots": [slot_readings(slots) for slots in seeds],
        "slots pooled": slot_readings(SlotStats.merged(seeds)),
        "slots control": slot_readings(SlotStats.merged(seeds)),
        "behaviour": [{}, {}, {}],
    }


def _synthetic_draws(draws: int = 5) -> list[dict]:
    """Return per-draw control readings of a team with no division of labour at all."""
    readings = []
    for draw in range(draws):
        slots = SlotStats(4)
        rng = np.random.default_rng(100 + draw)
        for episode in range(12):
            for step in range(10):
                for slot in range(4):
                    slots.record(
                        slot=slot,
                        step=step + 10 * episode,
                        values=np.array(
                            [3.0, 0.5 + 0.3 * float(rng.normal()), 10.0, 10.0]
                        ),
                        valid=np.array([True, True, True, True]),
                    )
            slots.close_episode()
        readings.append(slot_readings(slots))
    return readings


def test_the_per_seed_verdict_finds_what_the_pooled_figure_hides() -> None:
    """The reversal, through the code that prints it rather than through the statistic.

    ``slot_verdict`` reads ``level["slots"]``, which has held per-seed values since M8.3
    and which nothing printed. Fed the permuted specialist, every seed clears the
    matched control's largest draw while the **pooled** figure does not -- which is
    the shape of the reported null. Read the pooled row and the arm looks like noise;
    read the seeds and it is a perfect division of labour.
    """
    from scripts.m8_identity_report import slot_verdict

    level = _synthetic_level()
    draws = _synthetic_draws()
    reading = slot_verdict(level, draws, "slot strike rate", "slot share of variance")
    assert reading["above"] == 3, reading
    assert reading["verdict"] == "3/3"
    pooled = level["slots pooled"]["slot strike rate"]["slot share of variance"]
    assert pooled < reading["control max"], (pooled, reading["control max"])
    # And with no draws there is no verdict rather than a silent zero.
    blind = slot_verdict(level, None, "slot strike rate", "slot share of variance")
    assert blind["verdict"] == "--"
    assert np.isnan(blind["control max"])


def test_a_control_of_the_wrong_sample_size_is_refused() -> None:
    """An eta-squared over 240 cells is not a reference for one over 48.

    Measured through the shipped code over 3,000 noise draws: 0.0638 for one seed's 48
    cells, 0.0128 for the pooled control's 240. The report printed the second under the
    first for a whole milestone, so the sizes are now asserted to match rather than
    assumed to. Both directions: the matched draws pass, the pooled control does not.
    """
    from scripts.m8_identity_report import check_matched_control

    level = _synthetic_level()
    check_matched_control(level, _synthetic_draws())
    pooled_as_control = [level["slots pooled"]]
    with pytest.raises(AssertionError, match="not matched"):
        check_matched_control(level, pooled_as_control)
    with pytest.raises(AssertionError, match=r"\[48.0, 48.0, 48.0\] cells"):
        check_matched_control(level, pooled_as_control)


def test_a_table_that_cannot_be_printed_per_seed_is_refused() -> None:
    """M8.6 requires per-seed values of every table, so it is a guard and not a habit.

    The differentiation table was the one table that lacked them, and that omission
    hid a pooled figure 11x to 28x smaller than every seed behind it for a whole
    milestone. A level carrying fewer per-seed readings than there are seeds now fails
    before the table is printed rather than being quietly pooled.
    """
    from scripts.m3d_cost_sweep import SEEDS
    from scripts.m8_identity_report import check_per_seed

    level = _synthetic_level()
    assert len(level["slots"]) == len(list(SEEDS))
    check_per_seed("synthetic", level)

    one_seed = dict(level, **{"slots": level["slots"][:1]})
    with pytest.raises(AssertionError, match="per-seed slot readings"):
        check_per_seed("one seed", one_seed)
    no_behaviour = dict(level, **{"behaviour": []})
    with pytest.raises(AssertionError, match="per-seed behavioural readings"):
        check_per_seed("no behaviour", no_behaviour)


def test_the_width_cross_check_covers_the_per_slot_block() -> None:
    """The block this milestone is read off was outside every cross-check until M8.6.

    Fifteen behavioural columns were asserted bit-identical across the 136 -> 144 change
    while the four statistics the differentiation table is built from went unchecked. A
    uniform-random policy reads no observation, so every per-slot cell must agree
    exactly, and one cell moved by a hair must fail -- including the cell *counts*,
    because a control that reached the same ratio from a different number of cells is a
    different measurement wearing the same number.
    """
    from scripts.m8_identity_report import SLOT_COLUMNS, slots_agree

    here = _synthetic_level()["slots control"]
    slots_agree("here", here, "there", here)
    assert "cells" in SLOT_COLUMNS and "role pairs" in SLOT_COLUMNS
    for stat, column, value in (
        ("slot strike rate", "spread", 0.5),
        ("slot ally gap m", "role agreement", 0.5),
        ("slot speed m/s", "cells", 1.0),
        ("slot prey gap m", "per slot", [1.0, 2.0, 3.0, 4.0]),
    ):
        moved = {name: dict(block) for name, block in here.items()}
        moved[stat] = dict(moved[stat], **{column: value})
        with pytest.raises(AssertionError, match="does not reproduce"):
            slots_agree("here", moved, "there", here)


def test_the_per_draw_control_partitions_the_pooled_one() -> None:
    """Five draws read separately are the pooled control decomposed, not re-measured.

    The matched control only means anything if it is the same episodes: if the draws
    were a second measurement, the sizes would match while the samples did not. The
    guard is integer equality on the cell and role-pair counts, and it is asserted per
    statistic.
    """
    from scripts.m8_freeze import check_slot_partition

    draws = _synthetic_draws(draws=3)
    level = {
        "slots control": slot_readings(
            SlotStats.merged([SlotStats(4) for _ in range(1)])
        ),
        "control slots by draw": draws,
    }
    # A pooled block whose counts are the sum of the draws' passes; anything else fails.
    for stat in SLOT_STATS:
        level["slots control"][stat]["cells"] = sum(
            draw[stat]["cells"] for draw in draws
        )
        level["slots control"][stat]["role pairs"] = sum(
            draw[stat]["role pairs"] for draw in draws
        )
    check_slot_partition(level)
    level["slots control"]["slot strike rate"]["cells"] += 1.0
    with pytest.raises(AssertionError, match="does not partition"):
        check_slot_partition(level)


class _EchoPolicy:
    """A policy whose commanded action is a function of the identity block alone.

    Enough to drive :func:`~scripts.m8_freeze._accumulate`: the first channel reports
    how much of the block is set and the second which slot it names, so blanking the
    block and relabelling it move the action by different amounts, which is the whole
    point of measuring both.
    """

    def act_from_observations(self, observations, deterministic=False):
        """Return one action per agent, read off the identity one-hot."""
        block = {
            agent_id: vector[obs.IDENTITY_START :]
            for agent_id, vector in observations.items()
        }
        return {
            agent_id: np.array(
                [float(cells.sum()), float(np.argmax(cells))], dtype=np.float32
            )
            for agent_id, cells in block.items()
        }


def test_blanking_and_relabelling_one_block_are_two_readings() -> None:
    """``identity`` is a blanked group and a spread at once, and it had one counter.

    ``action_sensitivity`` keyed its accumulator by name, so asking both questions about
    the same block summed them and printed the total in both columns: 0.2876 where the
    two readings are 0.1748 and 0.1128. Nothing was wrong with either measurement and
    the table was wrong twice. The key is a (kind, name) pair now, and this pins it on
    the one input that can tell the two apart -- a block asked about both ways.
    """
    from scripts.m8_freeze import _accumulate
    from scripts.m8_identity_report import _identity_slots, identity_spreads

    columns = _identity_slots()
    vector = np.zeros(obs.OBS_DIM, dtype=np.float32)
    vector[obs.IDENTITY_START + 1] = 1.0
    totals = {("blank", "identity"): 0.0, ("spread", "identity"): 0.0}
    _accumulate(
        _EchoPolicy(),
        {"predator_0": vector},
        {"identity": columns},
        identity_spreads(4),
        totals,
    )
    assert set(totals) == {("blank", "identity"), ("spread", "identity")}
    assert totals[("blank", "identity")] > 0.0
    assert totals[("spread", "identity")] > 0.0
    # Blanking a one-hot moves this policy's first channel by exactly 1 and its slot
    # channel by 1; relabelling moves the slot channel over four labels and the first
    # not at all. The two readings must therefore differ, and a shared counter would
    # report their sum for both.
    assert totals[("blank", "identity")] != totals[("spread", "identity")]


def test_the_pack_columns_are_merged_only_while_the_arithmetic_holds() -> None:
    """One shift printed twice reads as two agreeing pieces of evidence.

    ``killers/kill (cyc)`` is ``1 + share of victims 2+`` exactly while no victim ever
    had a third contributor inside one strike cycle, which held on all four Milestone 8
    arms and on every arm this project has measured. The direction table printed both
    rows and they were byte-identical. The merge is therefore conditional on the data,
    and a third contributor brings the column back.
    """
    from scripts.m8_identity_report import pack_columns_are_one_reading

    def arm(cyc: float, victims: float, multi: float) -> dict:
        return {
            "behaviour pooled": {
                "killers/kill (cyc)": cyc,
                "victims": victims,
                "multi-killer victims": multi,
            }
        }

    # The ratio, not its printed rounding: 41 contributor-slots over 40 victims is
    # exactly one victim with a second killer and none with a third.
    exact = {"identity": arm(41.0 / 40.0, 40.0, 1.0)}
    frozen = {"arms": {"intent": arm(82.0 / 77.0, 77.0, 5.0)}}
    assert pack_columns_are_one_reading(exact, frozen) is True
    # 42 slots over 40 victims with one multi-killer victim is a victim with three
    # contributors, and then the two columns are not the same reading.
    triple = {"identity": arm(42.0 / 40.0, 40.0, 1.0)}
    assert pack_columns_are_one_reading(triple, frozen) is False
    assert (
        pack_columns_are_one_reading(
            exact, {"arms": {"intent": arm(84.0 / 77.0, 77.0, 5.0)}}
        )
        is False
    )


def _blockless_checkpoint(directory: Path, width: int) -> None:
    """Write a checkpoint at the given observation width, with no identity block."""
    import torch

    from src.algorithms.mappo import CHECKPOINT_FORMAT, CHECKPOINT_NAME, TEAMS

    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "config": {"env": {"num_predators": 4, "num_prey": 8}},
        "teams": {
            team: {"policy": {"actor.trunk.0.weight": torch.zeros((8, width))}}
            for team in TEAMS
        },
    }
    torch.save(payload, directory / CHECKPOINT_NAME)


def test_an_absent_identity_block_beside_todays_weights_is_refused(
    tmp_path: Path,
) -> None:
    """The hole ``_check_widths`` structurally cannot see, closed where it lives.

    An absent block resolves to ``visible=False``, which is a complete description of a
    run trained before the channel existed -- and such a run is 136 wide, so
    ``_check_widths`` refuses its weights by name. A checkpoint at **today's** 144 with
    no identity block would pass that guard, because the widths agree, and then replay
    the channel switched off: an identity arm measured as its own control, which is the
    Milestone 7 failure mode one block along. Unreachable today only because ``asdict``
    writes every block, which is a property of the writer rather than a guard.

    Both directions, because a guard that refused everything would also pass the first
    half: the 144-wide blockless run raises, the 136-wide one still resolves to blind,
    and the message names the width rather than saying "format mismatch".
    """
    from src.agents.actor_critic import OBS_DIM

    today = tmp_path / "today"
    _blockless_checkpoint(today, OBS_DIM)
    with pytest.raises(RunConfigError, match="records no identity block"):
        resolve_identity_config(today)
    with pytest.raises(RunConfigError, match=f"{OBS_DIM} wide"):
        resolve_identity_config(today)

    stale = tmp_path / "stale"
    _blockless_checkpoint(stale, OBS_DIM - obs.IDENTITY_DIM)
    assert resolve_identity_config(stale) == BLIND

    # And a run with no weights at all is exactly the case the absence exists for: the
    # width cross-check re-measures a pre-M8 arm's uniform-random control at 144, which
    # needs no weights and must still be allowed.
    import json

    weightless = tmp_path / "weightless"
    weightless.mkdir()
    (weightless / "summary.json").write_text(
        json.dumps({"config": {"env": {"arena_size": 80.0}}}), encoding="utf-8"
    )
    assert resolve_identity_config(weightless) == BLIND


def test_the_matched_control_is_the_pooled_control_decomposed(monkeypatch) -> None:
    """The per-draw probes must be ``collect_control``'s own episodes, split up.

    ``control_probes_by_draw`` and ``collect_control`` build one env, seed torch once
    and then run draw ``d`` over ``np.random.default_rng(d)`` on the same held-out
    layouts. That is what licenses a 48-cell draw as a control for a 48-cell seed: the
    matched control is the pooled one decomposed rather than a second measurement of it.
    Asserted on the real machinery, at one layout and two draws -- the point is the
    partition, not the estimate.
    """
    from scripts import m3d_cost_report, m4_time_report
    from scripts.viewer_behaviour_probe import SlotStats as _SlotStats

    run = fixtures.arm("m8_identity_carcass")
    for module in (m3d_cost_report, m4_time_report):
        monkeypatch.setattr(module, "EVAL_SEEDS", range(900_000, 900_001))
        monkeypatch.setattr(module, "CONTROL_DRAWS", 2)
    level = {"runs": [str(run).replace("\\", "/")]}

    probes = m4_time_report.control_probes_by_draw(level)
    assert len(probes) == 2
    pooled = slot_readings(m3d_cost_report.collect_control(level["runs"][0]).slots)
    decomposed = slot_readings(_SlotStats.merged([probe.slots for probe in probes]))
    for stat in SLOT_STATS:
        assert decomposed[stat]["cells"] == pooled[stat]["cells"], stat
        assert decomposed[stat]["role pairs"] == pooled[stat]["role pairs"], stat
        assert decomposed[stat]["per slot"] == pooled[stat]["per slot"], stat
        assert decomposed[stat]["spread"] == pooled[stat]["spread"], stat
    # Two draws of one layout is 4 slots x 1 episode each: "matched" is that equality.
    per_draw = [slot_readings(probe.slots) for probe in probes]
    assert [draw["slot speed m/s"]["cells"] for draw in per_draw] == [4.0, 4.0]
