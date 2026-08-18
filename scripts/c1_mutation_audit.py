"""Break each of Stage C's new behaviours on purpose, and check a test notices.

A green suite is evidence of nothing until it has been made to fail on
purpose. Stage C adds three things a milestone could most
easily have got silently wrong, and each of them fails **without raising**:

* **Generation depth.** A counter that always writes 1 reports "babies were born" for
  every arm forever, which is the answer Q1 is trying to distinguish from. A counter
  that reads the mother alone reports a newborn father's child as first-generation.
  Both produce a full table.
* **The uniform scaling.** A per-second rate left out of ``PER_SECOND_RATES`` is a
  second variable inside an arm whose whole claim is that only the clock moved, and
  nothing about the run would look wrong. Scaling ``base_drain`` alone is the Milestone
  4 formula and it is clock-NEGATIVE; it also completes and prints.
* **The year replay's arena.** This is the Milestone 7 defect's exact shape. One line in
  ``build_year_env`` decides whether the C1 arms are measured against the year being
  reported or against one twice as long, and the wrong version left 307 tests green in
  its M7 incarnation while manufacturing a headline.

The machinery -- :class:`~scripts.m7_mutation_audit.Mutation`, the apply/restore
sequence, the byte-for-byte revert in a ``finally`` block, the ``__pycache__`` clear
between cases, and the verdict on the NAMED test rather than the return code -- is
Milestone 7's and is imported rather than copied.

``SURVIVED`` in the output is a failing audit: the sabotage was invisible to the suite,
which is the same thing as the behaviour being untested.

Run: ``python -m scripts.c1_mutation_audit``
"""

from __future__ import annotations

import sys

from scripts.m7_mutation_audit import Mutation, main

CORE = "src/envs/core_env.py"
MAPPO = "src/algorithms/mappo.py"
SWEEP = "scripts/m3d_cost_sweep.py"
C1 = "scripts/c1_stage_c.py"
C2 = "scripts/c2_biological_year.py"
PROBE = "scripts/c1_population_probe.py"
STAGE_C = "tests/test_stage_c.py"

UNITS_TEST = STAGE_C + "::test_every_metabolic_field_is_classified_by_its_unit"
LITERAL_TEST = (
    STAGE_C + "::test_the_scaled_rates_are_the_six_this_test_names_and_no_others"
)
HEALTH_TEST = (
    STAGE_C + "::test_health_regen_is_a_per_second_rate_and_the_order_left_it_out"
)
CLOCK_TEST = (
    STAGE_C
    + "::test_uniform_scaling_stretches_the_starvation_clock_by_exactly_the_factor"
)
BASE_TEST = (
    STAGE_C + "::test_the_generated_c1_arms_are_their_m9_partners_with_the_clock_moved"
)
SIRE_TEST = STAGE_C + "::test_a_child_takes_the_deeper_parents_generation_plus_one"
DEPTH_TEST = STAGE_C + "::test_a_second_generation_birth_is_counted_as_one"
TRAINER_TEST = (
    STAGE_C + "::test_the_trainer_reports_generation_depth_over_a_whole_episode"
)
REPLAY_TEST = (
    STAGE_C + "::test_the_year_replay_runs_every_arm_at_the_shipped_metabolism"
)
ZERO_TEST = STAGE_C + "::test_the_initial_roster_is_generation_zero"
PROBE_TEST = STAGE_C + "::test_the_population_probe_replays_each_arm_in_its_own_arena"
CONTROL_TEST = (
    STAGE_C + "::test_the_c1_control_cross_check_catches_a_control_that_moved"
)
FENCE_TEST = STAGE_C + "::test_the_year_table_survives_a_delivered_scale_row"
ROUND_TRIP_TEST = (
    STAGE_C + "::test_every_arm_is_labelled_with_the_milestone_that_trained_it"
)
WIRING_TEST = STAGE_C + "::test_the_year_replay_reads_each_arms_own_checkpoint"

# The C2 table's header and its formatter, as one contiguous span, so the sabotage below
# can delete the incomparability column from **both** in a single patch.
#
# Patching the header alone leaves the formatter still writing the column, the row comes
# out 11 characters wider than its header, and the WIDTH assertion fires first -- so the
# four literals added to catch this case are never reached and could be deleted tomorrow
# with the audit still reporting a clean run. A mutation caught by the wrong assertion
# is evidence about that assertion and nothing else. Both halves shrink together here,
# so the width check passes and the literal is what has to catch it.
COLUMN_PRESENT = (
    "HEADER = (",
    "    f\"{'arm':11s} {'seed':4s} {'pol':5s} {'trained_at':11s} "
    "{'median':>7s} {'min':>6s} \"",
    "    f\"{'max':>6s} {'t_starve':>9s} {'wolf_d':>7s} {'hare_d':>7s} "
    "{'kills':>7s} \"",
    "    f\"{'preyEver':>9s} {'gen':>4s} {'toYear':>7s} {'year?':>6s}\"",
    ")",
    "",
    "",
    "def format_row(arm: str, seed: int, tag: str, tally: dict, cap: int) -> str:",
    '    """Return one table line, so the fence in the tests can measure a REAL one.',
    "",
    "    Split out for the same reason C1's is: a print collision is invisible "
    "until two",
    "    columns touch, and the widths that matter are the DELIVERED ones. Here "
    "that is a",
    "    4,884 step median beside a 4-digit kill count, which",
    "    ``test_the_year_table_survives_a_delivered_scale_row`` supplies.",
    '    """',
    '    starvations = tally["starvation_times_median"]',
    "    return (",
    "        f\"{arm:11s} {seed:<4d} {tag:5s} {tally['trained_under']:11s} \"",
    "        f\"{tally['steps_median']:7.1f} \"",
)
COLUMN_DELETED = (
    "HEADER = (",
    "    f\"{'arm':11s} {'seed':4s} {'pol':5s} {'median':>7s} {'min':>6s} \"",
    "    f\"{'max':>6s} {'t_starve':>9s} {'wolf_d':>7s} {'hare_d':>7s} "
    "{'kills':>7s} \"",
    "    f\"{'preyEver':>9s} {'gen':>4s} {'toYear':>7s} {'year?':>6s}\"",
    ")",
    "",
    "",
    "def format_row(arm: str, seed: int, tag: str, tally: dict, cap: int) -> str:",
    '    """Return one table line, so the fence in the tests can measure a REAL one.',
    "",
    "    Split out for the same reason C1's is: a print collision is invisible "
    "until two",
    "    columns touch, and the widths that matter are the DELIVERED ones. Here "
    "that is a",
    "    4,884 step median beside a 4-digit kill count, which",
    "    ``test_the_year_table_survives_a_delivered_scale_row`` supplies.",
    '    """',
    '    starvations = tally["starvation_times_median"]',
    "    return (",
    '        f"{arm:11s} {seed:<4d} {tag:5s} "',
    "        f\"{tally['steps_median']:7.1f} \"",
)

# The inheritance, in one place: read the deeper parent, add one, write it to the child.
INHERITANCE = (
    "        parent_depth = int(world.generation[mother])",
    "        if sire >= 0:",
    "            parent_depth = max(parent_depth, int(world.generation[sire]))",
    "        world.generation[child] = parent_depth + 1",
)

MUTATIONS = (
    # --- Generation depth: three ways to report a plausible wrong number --------
    Mutation(
        "every newborn is generation 1, so no lineage ever deepens",
        CORE,
        INHERITANCE,
        ("        world.generation[child] = 1",),
        (DEPTH_TEST, SIRE_TEST, TRAINER_TEST),
    ),
    Mutation(
        "only the mother's depth counts, so a newborn father's child is generation 1",
        CORE,
        INHERITANCE,
        (
            "        parent_depth = int(world.generation[mother])",
            "        world.generation[child] = parent_depth + 1",
        ),
        (SIRE_TEST,),
    ),
    Mutation(
        "the birth histogram is keyed by the mother's depth, not the child's",
        CORE,
        ("            depth = int(world.generation[child])",),
        ("            depth = int(world.generation[mother])",),
        (DEPTH_TEST, SIRE_TEST),
    ),
    Mutation(
        "the roster does not start at generation zero",
        "src/envs/observation.py",
        ("        self.generation = np.zeros(count, dtype=np.int32)",),
        ("        self.generation = np.ones(count, dtype=np.int32)",),
        (ZERO_TEST, DEPTH_TEST, SIRE_TEST),
    ),
    Mutation(
        "the deepest generation is read over the LIVING rows only",
        MAPPO,
        ("            stats.max_generation[team] = int(world.generation[rows].max())",),
        (
            "            live = rows[world.alive[rows]]",
            "            stats.max_generation[team] = int(",
            "                world.generation[live].max() if live.size else 0",
            "            )",
        ),
        (TRAINER_TEST,),
    ),
    # --- The uniform scaling: the silent second variable ------------------------
    Mutation(
        "health_regen is dropped from the per-second rates",
        CORE,
        ('    "health_regen",',),
        ('    # "health_regen",',),
        (UNITS_TEST, HEALTH_TEST),
    ),
    # The two routes by which a rate can stop being scaled, both of which were open
    # here once: ``move_drain`` and ``sprint_drain`` were pinned by NOTHING: the
    # clock invariant reads only base_drain, rest_regen and starvation_health_drain,
    # health_regen is pinned by name, and the one test that checks which fields moved
    # asserted against ``set(PER_SECOND_RATES)`` -- so the assertion moved with the
    # sabotage and 430 tests stayed green while a C1 arm ran full-rate movement drain
    # against half-rate base drain. Both routes are covered now by a literal six-name
    # set and a per-field check.
    Mutation(
        "move_drain leaves the scaled rates, and the partition test cannot see it",
        CORE,
        ('    "move_drain",', '    "sprint_drain",'),
        ('    "sprint_drain",',),
        (LITERAL_TEST, BASE_TEST),
    ),
    Mutation(
        "sprint_drain leaves the scaled rates",
        CORE,
        ('    "sprint_drain",', '    "starvation_health_drain",'),
        ('    "starvation_health_drain",',),
        (LITERAL_TEST, BASE_TEST),
    ),
    # The same defect by its other route, and the one a RECLASSIFICATION produces: every
    # tuple stays intact, the partition stays exact and disjoint, and the rate simply is
    # not divided. Only the per-field checks can see this one.
    Mutation(
        "scale_metabolism silently skips move_drain while still listing it",
        CORE,
        (
            "        **{name: getattr(metabolism, name) / factor "
            "for name in PER_SECOND_RATES},",
        ),
        (
            "        **{",
            "            name: getattr(metabolism, name) / factor",
            "            for name in PER_SECOND_RATES",
            '            if name != "move_drain"',
            "        },",
        ),
        (LITERAL_TEST, BASE_TEST),
    ),
    Mutation(
        "the scaling is the M9 formula: base_drain alone, rest_regen held",
        CORE,
        (
            "    return replace(",
            "        metabolism,",
            "        **{name: getattr(metabolism, name) / factor "
            "for name in PER_SECOND_RATES},",
            "    )",
        ),
        ("    return replace(metabolism, base_drain=metabolism.base_drain / factor)",),
        (CLOCK_TEST,),
    ),
    Mutation(
        "the C1 episode is not stretched with the clock",
        C1,
        ("EPISODE_STEPS = int(SHIPPED_STEPS * SCALE)",),
        ("EPISODE_STEPS = SHIPPED_STEPS",),
        (CLOCK_TEST,),
    ),
    Mutation(
        "the generated arm ignores its base and starts from the shipped default",
        SWEEP,
        ('    raw = yaml.safe_load(base.read_text(encoding="utf-8"))',),
        ('    raw = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))',),
        (BASE_TEST,),
    ),
    # --- The two replays' arenas: the Milestone 7 defect, in both directions ----
    Mutation(
        "the year replay resolves each run's own metabolism instead of the shipped one",
        C2,
        ("        metabolism=TrainerConfig.load(SHIPPED_CONFIG).metabolism,",),
        ("        metabolism=resolve_metabolism_config(run),",),
        (REPLAY_TEST,),
    ),
    Mutation(
        "the population probe imposes the shipped metabolism instead of the run's own",
        PROBE,
        ("        metabolism=resolve_metabolism_config(run),",),
        ('        metabolism=TrainerConfig.load("configs/default.yaml").metabolism,',),
        (PROBE_TEST,),
    ),
    # The self-referential fence, fourth appearance. Deleting the incomparability column
    # from ``HEADER`` and ``format_row`` together left the whole suite green, because
    # the delivered-scale fence compared the row against ``HEADER`` -- the same constant
    # the formatter reads -- so the expectation moved with the sabotage. That re-armed
    # the very defect the column was added to fix: an M9 row printed beside a C1 row
    # with nothing saying they were trained in different arenas.
    #
    # **The anchor spans BOTH edits, and here is why.** Patching ``HEADER`` alone
    # leaves the formatter still writing the column, so the row is 11 characters wider
    # than its header and the WIDTH assertion fires first -- the four literals added to
    # catch this are never reached, and deleting them tomorrow would leave the audit
    # still reporting a clean run. A mutation that is caught by the wrong assertion is
    # evidence about that assertion and about nothing else. This is the sabotage in its
    # real shape: both halves, so both shrink together and the width check passes.
    Mutation(
        "the incomparability column is deleted from the year table entirely",
        C2,
        COLUMN_PRESENT,
        COLUMN_DELETED,
        (FENCE_TEST,),
    ),
    # The same family one link up, and the reason the fence above cannot see it: it
    # tests ``format_row`` in isolation, so it proves the column EXISTS and holds its
    # width and says nothing about the value in it. With a constant here every printed
    # row -- including the six C1 rows -- claims Milestone 9 training, which is N2's
    # defect in content rather than existence, and 431 tests stayed green.
    Mutation(
        "every row is tagged with one milestone, so six of them claim the wrong arena",
        C2,
        ('        "trained_under": milestone,',),
        ('        "trained_under": "M9_200step",',),
        (ROUND_TRIP_TEST,),
    ),
    # And the link ABOVE that one, which nothing so far has reached. ``main``
    # builds each run directory from the arm name; point every arm at one checkpoint and
    # all twelve rows describe the same policy under twelve different labels. The C3
    # cross-check cannot catch it -- it asserts the controls are IDENTICAL, which this
    # makes more true, not less.
    # The anchor reaches the line below it because ``run = str(RUNS / arm / ...)``
    # appears twice in this file -- once here and once in the metabolism guard -- and a
    # two-match anchor patches both places and tests neither cleanly.
    Mutation(
        "every arm replays one checkpoint while the table labels twelve",
        C2,
        (
            '            run = str(RUNS / arm / f"seed{seed}")',
            '            for tag, random_actions in (("C2", False), ("C3", True)):',
        ),
        (
            '            run = str(RUNS / "m9_stage_a" / f"seed{seed}")',
            '            for tag, random_actions in (("C2", False), ("C3", True)):',
        ),
        (WIRING_TEST,),
    ),
    # --- The control cross-check: the M7 defect's other half, which PRINTED ----
    Mutation(
        "the C1 control cross-check prints a behavioural difference instead of raising",
        C1,
        ("            assert left[column] == right[column], (",),
        ("            _ = left[column] == right[column] or print(",),
        (CONTROL_TEST,),
    ),
    Mutation(
        "a control whose return never moved passes the cross-check",
        C1,
        ("            assert moved > 0.0, (",),
        ("            assert moved >= 0.0, (",),
        (CONTROL_TEST,),
    ),
)


if __name__ == "__main__":
    sys.exit(main(MUTATIONS))
