"""Break each of Milestone 8's new behaviours on purpose, and check a test notices.

A green suite is evidence of nothing until it has been made to fail on purpose. Every
assertion Milestone 8 added is verified here by the mutation it is supposed to catch,
and the verification is a committed command rather than a claim in a report.

The machinery -- :class:`~scripts.m7_mutation_audit.Mutation`, the apply/restore
sequence, the byte-for-byte revert in a ``finally`` block -- is Milestone 7's and is
imported rather than copied. What is new here is the list, and two entries in it are
the direct descendants of the worst defect Milestone 7 shipped:
``build_env`` resolves a **fourth** config block now, and the fourth one has the same
failure mode as the third. With ``identity=None`` the probe replays every arm with the
channel switched on, including the pre-Milestone-8 controls whose whole purpose is to
reproduce the frozen 136-wide ones.

``SURVIVED`` in the output is a failing audit: the sabotage was invisible to the
suite, which is the same thing as the behaviour being untested.

Run: ``python -m scripts.m8_mutation_audit``
"""

from __future__ import annotations

import sys

from scripts.m7_mutation_audit import Mutation, main

OBSERVATION = "src/envs/observation.py"
LOADER = "src/visualization/run_loader.py"
MAPPO = "src/algorithms/mappo.py"
PROBE = "scripts/viewer_behaviour_probe.py"
M8 = "tests/test_m8_identity.py"
M7 = "tests/test_m7_carcass.py"
ENV = "tests/test_environment.py"

ONE_HOT_TEST = M8 + "::test_the_identity_block_is_a_one_hot_of_the_agents_own_team_slot"
PATHS_TEST = M8 + "::test_both_observation_paths_write_the_same_identity_block"
SWAP_TEST = (
    M8 + "::test_two_teammates_with_swapped_states_now_differ_by_exactly_the_identity"
)
REFUSAL_TEST = M8 + "::test_a_team_larger_than_the_one_hot_is_refused_at_construction"
BLIND_TEST = (
    M8 + "::test_an_invisible_identity_block_is_zeroed_and_the_width_is_unchanged"
)
ABSENT_TEST = (
    M8 + "::test_an_absent_identity_block_is_a_run_that_had_no_identity_channel"
)
DEFAULT_TEST = M8 + "::test_the_committed_default_carries_no_identity_block"
WIRING_TEST = (
    M8 + "::test_the_identity_channel_reaches_the_arena_and_the_run_records_it"
)
PROBE_TEST = M8 + "::test_the_probe_replays_each_arm_in_its_own_identity_setting"
ARENA_TEST = (
    M7 + "::test_the_probe_replays_each_arm_in_its_own_arena_and_not_the_shipped_one"
)
LAYOUT_TEST = ENV + "::test_observation_block_widths_sum_to_the_vector_length"
SLOT_FIXED_TEST = (
    M8 + "::test_a_slot_is_fixed_for_the_episode_and_survives_a_teammates_death"
)
SEPARATE_TEST = (
    M8 + "::test_the_slot_columns_separate_two_slots_that_behaved_differently"
)
INVALID_TEST = (
    M8 + "::test_an_invalid_statistic_enters_neither_the_sum_nor_its_denominator"
)
ROLE_TEST = (
    M8 + "::test_role_agreement_is_one_for_a_stable_ordering_and_zero_for_a_swapped_one"
)
ONE_STEP_TEST = M8 + "::test_a_pair_whose_overlap_is_one_step_is_not_a_role_observation"
VARIANCE_TEST = (
    M8 + "::test_the_slot_share_of_variance_separates_the_slot_from_the_episode"
)
POOLING_TEST = (
    M8 + "::test_pooling_slot_statistics_over_seeds_is_addition_not_a_mean_of_means"
)
SPAWN_TEST = M8 + "::test_the_spawn_floor_reads_step_zero_and_nothing_else"
INSTRUMENT_TEST = (
    M8 + "::test_the_probe_records_one_slot_reading_per_live_predator_step"
)

MUTATIONS = (
    Mutation(
        "the batched path never writes the identity one-hot",
        OBSERVATION,
        (
            "    if world.identity.visible:",
            "        columns = IDENTITY_START + world.team_slot[rows]",
            "        block[np.arange(rows.size), columns] = 1.0",
        ),
        ("    if False:", "        columns = 0", "        pass"),
        (ONE_HOT_TEST, SWAP_TEST),
    ),
    Mutation(
        "the reference builder omits the identity block",
        OBSERVATION,
        ("            identity_vector(agent),",),
        ("            np.zeros(IDENTITY_DIM, dtype=np.float32),",),
        (PATHS_TEST,),
    ),
    Mutation(
        "the one-hot is over the roster instead of the agent's own team",
        OBSERVATION,
        ("        columns = IDENTITY_START + world.team_slot[rows]",),
        ("        columns = IDENTITY_START + rows",),
        (ONE_HOT_TEST,),
    ),
    Mutation(
        "a slot is a world row rather than an index within its team",
        OBSERVATION,
        ("            self.team_slot[rows] = np.arange(rows.size, dtype=np.int64)",),
        ("            self.team_slot[rows] = rows",),
        (SLOT_FIXED_TEST, ONE_HOT_TEST),
    ),
    Mutation(
        "a roster too large for the one-hot is accepted",
        OBSERVATION,
        (
            "        if self.identity.visible:",
            "            for team, rows in self._roster_rows.items():",
        ),
        (
            "        if False:",
            "            for team, rows in self._roster_rows.items():",
        ),
        (REFUSAL_TEST,),
    ),
    Mutation(
        "the identity block is inserted rather than appended",
        OBSERVATION,
        ("IDENTITY_START = SELF_STATE_DIM + RAYCAST_DIM + DENSITY_DIM + GLOBAL_DIM",),
        ("IDENTITY_START = SELF_STATE_DIM + RAYCAST_DIM + DENSITY_DIM",),
        (LAYOUT_TEST,),
    ),
    Mutation(
        "an absent identity block is read as the shipped default",
        LOADER,
        ("        return IdentityConfig(visible=False)",),
        ("        return IdentityConfig()",),
        (ABSENT_TEST, ARENA_TEST),
    ),
    Mutation(
        "an incomplete identity block is defaulted instead of refused",
        LOADER,
        ("    if missing:",),
        ("    if False:",),
        (ABSENT_TEST,),
    ),
    Mutation(
        "the trainer ignores the identity section of a config",
        MAPPO,
        ('            identity=_from_mapping(IdentityConfig, raw.get("identity")),',),
        ("            identity=IdentityConfig(),",),
        (DEFAULT_TEST,),
    ),
    Mutation(
        "the arena drops the identity config the trainer hands it",
        MAPPO,
        (
            "            carcass=config.carcass,",
            "            identity=config.identity,",
        ),
        ("            carcass=config.carcass,",),
        (WIRING_TEST,),
    ),
    Mutation(
        "the probe replays every arm under the shipped identity setting",
        PROBE,
        ("        identity=resolve_identity_config(run),",),
        ("        identity=None,",),
        (PROBE_TEST, ARENA_TEST),
    ),
)

# The Milestone 8.3 instrument. Every reading in the differentiation table comes out of
# these lines, and each has a failure mode that leaves the table populated and wrong.
SLOT_MUTATIONS = (
    Mutation(
        "an invalid statistic still advances its denominator",
        PROBE,
        ("        self.count[:, slot] += valid",),
        ("        self.count[:, slot] += 1.0",),
        (INVALID_TEST,),
    ),
    Mutation(
        "every slot's readings are attributed to slot 0",
        PROBE,
        ("            slot=int(world.team_slot[row]),",),
        ("            slot=0,",),
        (INSTRUMENT_TEST,),
    ),
    Mutation(
        "the strike channel counts pulls the cooldown will discard",
        PROBE,
        ("                    float(firing and ready),",),
        ("                    float(firing),",),
        (INSTRUMENT_TEST,),
    ),
    Mutation(
        "the episode boundary never closes, so no cell is ever recorded",
        PROBE,
        ("    probe.slots.close_episode()",),
        ("    pass",),
        (INSTRUMENT_TEST,),
    ),
    Mutation(
        "a half with no sample in it is averaged anyway",
        PROBE,
        ("                    if empty:",),
        ("                    if False:",),
        (ONE_STEP_TEST,),
    ),
    Mutation(
        "every pair is recorded as agreeing with itself",
        PROBE,
        ("                    self.agree[index] += float(signs[0] == signs[1])",),
        ("                    self.agree[index] += 1.0",),
        (ROLE_TEST,),
    ),
    Mutation(
        "the spawn floor reads the last step instead of the first",
        PROBE,
        ("                values, valid = self._episode[slot][0]",),
        ("                values, valid = self._episode[slot][steps[-1]]",),
        (SPAWN_TEST,),
    ),
    Mutation(
        "pooling over seeds overwrites instead of adding",
        PROBE,
        ("                getattr(pooled, name)[...] += getattr(part, name)",),
        ("                getattr(pooled, name)[...] = getattr(part, name)",),
        (POOLING_TEST,),
    ),
    Mutation(
        "the between-slot sum of squares is not divided by the cell count",
        PROBE,
        ("        squares = sums[occupied] ** 2 / cells[occupied]",),
        ("        squares = sums[occupied] ** 2",),
        (VARIANCE_TEST,),
    ),
    Mutation(
        "the between-slot spread is reported as zero",
        PROBE,
        ("        spread = float(np.ptp(means[live])) if live.any() else empty",),
        ("        spread = 0.0",),
        (SEPARATE_TEST,),
    ),
)

MUTATIONS = MUTATIONS + SLOT_MUTATIONS

# The report's own guards. In Milestone 7 ``control_cross_check`` printed where it
# should have raised, so every cross-arm invariant this milestone relies on is an
# assertion -- and the claim that every one of them is *mutated* here was too broad.
# Mutated: the two ``check_frozen`` guards, the two relabelling readings, the two
# premise asserts, and every guard the M8.6 fix added (below), including the
# per-slot half of both cross-checks. NOT mutated, and stated rather than implied: the
# behavioural column loops of ``control_cross_check`` and ``control_reproduces``,
# ``read_identity_arm``'s visibility assert, ``SlotStats.merged``'s roster assert and
# the ``IDENTITY_START`` layout assert. Those live in code no test invokes -- the report
# needs three trained seeds per arm and a GPU hour -- so a mutation here would have
# nothing to run. They were fired by hand instead, which is weaker, and is why it is
# written down here rather than left for a reader to infer from the list.
REPORT = "scripts/m8_identity_report.py"
FROZEN_TEST = M8 + "::test_the_frozen_check_refuses_a_change_in_the_instrument"
RELABEL_TEST = M8 + "::test_the_identity_relabelling_covers_every_slot_the_arena_builds"
PREMISE_TEST = M8 + "::test_the_premise_report_asserts_rather_than_prints"

REPORT_MUTATIONS = (
    Mutation(
        "the width gap is not checked against the identity block",
        REPORT,
        ("    assert widened == obs.OBS_DIM, (",),
        ("    assert widened <= obs.OBS_DIM, (",),
        (FROZEN_TEST,),
    ),
    Mutation(
        "an instrument change since the freeze is tolerated",
        REPORT,
        ("        assert frozen[key] == live, (",),
        ("        assert frozen[key] is not None, (",),
        (FROZEN_TEST,),
    ),
    Mutation(
        "the relabelling only ever writes slot 0's one-hot",
        REPORT,
        ('    return {"identity": (columns, [eye[slot] for slot in range(hunters)])}',),
        ('    return {"identity": (columns, [eye[0] for _ in range(hunters)])}',),
        (RELABEL_TEST,),
    ),
    Mutation(
        "the relabelling writes into the global signals instead",
        REPORT,
        ("    return obs.IDENTITY_START + np.arange(obs.IDENTITY_DIM)",),
        ("    return obs.IDENTITY_START - obs.GLOBAL_DIM + np.arange(obs.GLOBAL_DIM)",),
        (RELABEL_TEST,),
    ),
    Mutation(
        "a float moving outside the identity block is printed, not raised",
        REPORT,
        ('    assert reading["outside the identity block"] == 0.0, (',),
        ('    assert reading["outside the identity block"] >= 0.0, (',),
        (PREMISE_TEST,),
    ),
    Mutation(
        "a critic blind to the slot swap is printed, not raised",
        REPORT,
        ('    assert reading["critic cells moved"] > 0.0, (',),
        ('    assert reading["critic cells moved"] >= 0.0, (',),
        (PREMISE_TEST,),
    ),
)

MUTATIONS = MUTATIONS + REPORT_MUTATIONS

# The guards added by the M8.6 fix, and the defect it corrected. Every assertion that
# fix added is here with the test that catches it: these are the statistics the
# differentiation conclusion reversed on, so an untested guard over them is the same
# defect one level up.
FREEZE = "scripts/m8_freeze.py"
POOLED_TEST = M8 + "::test_the_per_seed_verdict_finds_what_the_pooled_figure_hides"
MATCHED_TEST = M8 + "::test_a_control_of_the_wrong_sample_size_is_refused"
PER_SEED_TEST = M8 + "::test_a_table_that_cannot_be_printed_per_seed_is_refused"
SLOT_CROSS_TEST = M8 + "::test_the_width_cross_check_covers_the_per_slot_block"
PARTITION_TEST = M8 + "::test_the_per_draw_control_partitions_the_pooled_one"
TWO_READINGS_TEST = M8 + "::test_blanking_and_relabelling_one_block_are_two_readings"
MERGE_TEST = M8 + "::test_the_pack_columns_are_merged_only_while_the_arithmetic_holds"
BLIND_WIDTH_TEST = (
    M8 + "::test_an_absent_identity_block_beside_todays_weights_is_refused"
)

REMEDIATION_MUTATIONS = (
    Mutation(
        "the differentiation table reads the pooled figure, not the seeds",
        REPORT,
        ('    per_seed = [seed[stat][column] for seed in level["slots"]]',),
        (
            '    pooled = level["slots pooled"][stat][column]',
            '    per_seed = [pooled for _ in level["slots"]]',
        ),
        (POOLED_TEST,),
    ),
    Mutation(
        "a control of another sample size is accepted as matched",
        REPORT,
        ("        assert set(seeds) == set(sizes) and len(set(seeds)) == 1, (",),
        ("        assert seeds and sizes, (",),
        (MATCHED_TEST,),
    ),
    Mutation(
        "a table with no per-seed values is printed pooled instead",
        REPORT,
        ('    assert len(level["slots"]) == seeds, (',),
        ('    assert len(level["slots"]) >= 0, (',),
        (PER_SEED_TEST,),
    ),
    Mutation(
        "the per-slot half of the width cross-check compares nothing",
        REPORT,
        ("            assert _same(here[stat][column], there[stat][column]), (",),
        ("            assert here[stat][column] is not None, (",),
        (SLOT_CROSS_TEST,),
    ),
    Mutation(
        "every per-slot cell counts as agreeing with every other",
        REPORT,
        ("    if np.isnan(left) and np.isnan(right):",),
        ("    if True:",),
        (SLOT_CROSS_TEST,),
    ),
    Mutation(
        "the merge holds whatever the contributor counts say",
        REPORT,
        ('        if abs(beyond_a_second - pooled["multi-killer victims"]) >= 1e-9:',),
        ("        if False:",),
        (MERGE_TEST,),
    ),
    Mutation(
        "the per-draw control need not partition the pooled one",
        FREEZE,
        ("            assert summed == pooled[column], (",),
        ("            assert summed >= 0.0, (",),
        (PARTITION_TEST,),
    ),
    Mutation(
        "blanking and relabelling one block share an accumulator again",
        FREEZE,
        ('            totals[("spread", name)] += moved',),
        ('            totals[("blank", name)] += moved',),
        (TWO_READINGS_TEST,),
    ),
    Mutation(
        "an absent identity block beside today's weights is read as blind",
        LOADER,
        ("        _refuse_a_blind_arm_at_todays_width(directory)",),
        ("        pass",),
        (BLIND_WIDTH_TEST,),
    ),
)

MUTATIONS = MUTATIONS + REMEDIATION_MUTATIONS


if __name__ == "__main__":
    sys.exit(main(MUTATIONS))
