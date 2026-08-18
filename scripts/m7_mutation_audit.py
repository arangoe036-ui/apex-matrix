"""Break each of Milestone 7's new behaviours on purpose, and check a test notices.

A green suite is evidence of nothing until it has been made to fail on purpose, and two
tests in this repository could never fail. So
every assertion Milestone 7 added is verified here by the mutation it is supposed to
catch, and the verification is a committed command rather than a claim in a report.

Each entry is a small sabotage of the source, the tests that must go red because of it,
and nothing else. The file is restored from memory in a ``finally`` block and the
restoration is asserted byte for byte, so an interrupted run cannot leave a mutation
behind. ``SURVIVED`` in the output is a failing audit: it means the sabotage was
invisible to the suite, which is the same thing as the behaviour being untested.

Two mutations here were survived by the first version of the tests and each found a real
hole: a rollout in which every kill was solo cannot tell the two credit rules apart, and
nothing asserted that the arena the trainer builds is handed the carcass rule at all --
which would have trained both arms as the control while their own configs recorded the
treatment.

The last three were survived by the whole shipped suite, and the first of them is the
worst defect this project has had. ``build_env`` resolves the carcass rule, the traits
and the metabolism per run, and **none of those three lines was covered**: with
``carcass=None`` the probe measures every arm under the damage-weighted split, 307 tests
still pass, and ``scripts.m7_carcass_report`` completes at exit 0 with both clauses of
the discriminator firing on two arms replayed in the reference arena. Every other
finding in this repository made the work look worse than it was; that one manufactures
a headline. It is a mutation here now, and so are its two identical twins, from
Milestones 5 and 3a.

Run: ``python -m scripts.m7_mutation_audit``
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

CORE = "src/envs/core_env.py"
LOADER = "src/visualization/run_loader.py"
MAPPO = "src/algorithms/mappo.py"
SWEEP = "scripts/m3d_cost_sweep.py"
PROBE = "scripts/viewer_behaviour_probe.py"
M7 = "tests/test_m7_carcass.py"
ENV = "tests/test_environment.py"


@dataclass(frozen=True)
class Mutation:
    """One sabotage, and the tests that must fail because of it.

    ``before`` and ``after`` are tuples of source lines rather than one string, so no
    anchor has to be written as a line this project's own limit would refuse.
    """

    label: str
    path: str
    before: tuple[str, ...]
    after: tuple[str, ...]
    tests: tuple[str, ...]


CREDIT_RULE = (
    "        if carcass.undivided_capture_credit:",
    "            credit = np.where(contributed, 1.0, 0.0)",
    "        else:",
    "            credit = damage_share",
)
ENERGY_RULE = (
    "            damage_share + carcass.carcass_share * (1.0 - damage_share),",
)
INTENT_LEVELS = (
    "            (MAX_SPEED, MAX_SPEED),",
    "            (HARE_PREDATOR_SPEED, HARE_PREY_SPEED),",
)
# Three resolve functions share the first two lines of this guard, so the anchor has to
# reach the message to name the carcass one.
INCOMPLETE_GUARD = (
    "    if absent:",
    "        raise RunConfigError(",
    '            f"{directory} records an incomplete carcass block: '
    'missing {absent}. A "',
)
SPLIT_TEST = ENV + "::test_two_predators_striking_one_prey_split_the_capture_evenly"
UNEQUAL_TEST = (
    ENV + "::test_the_capture_split_follows_damage_dealt_over_the_preys_lifetime"
)
FREE_RIDER_TEST = (
    ENV + "::test_a_predator_that_dealt_no_damage_is_paid_nothing_for_a_teammates_kill"
)
DEATH_CAUSE_TEST = (
    ENV + "::test_captures_equal_predation_deaths_and_starvation_is_counted_apart"
)
WHOLE_CARCASS_TEST = (
    M7 + "::test_a_whole_carcass_feeds_every_contributor_and_a_lean_one_splits"
)
ABSENT_BLOCK_TEST = M7 + "::test_the_absent_carcass_block_is_the_pre_milestone_7_arena"
ONE_BLOCK_TEST = (
    M7 + "::test_the_carcass_arm_differs_from_the_m6_reference_in_one_block"
)
ROLLOUT_TEST = (
    M7 + "::test_captures_stay_one_per_dead_prey_over_a_whole_undivided_rollout"
)
INCOMPLETE_TEST = (
    M7 + "::test_a_run_recording_an_incomplete_carcass_block_refuses_to_be_replayed"
)
AXIS_TEST = "tests/test_tuning_map.py::test_only_a_control_level_sits_off_the_dial_axis"
ARENA_TEST = (
    M7 + "::test_the_probe_replays_each_arm_in_its_own_arena_and_not_the_shipped_one"
)
PAID_TEST = (
    M7
    + "::test_the_probe_counts_the_pairs_the_arena_paid_and_not_the_ones_it_could_not"
)
STALE_TEST = (
    M7 + "::test_a_payee_whose_last_hit_was_a_cycle_earlier_is_counted_as_stale"
)

MUTATIONS = (
    Mutation(
        "credit ignores the flag and always divides",
        CORE,
        CREDIT_RULE,
        ("        credit = damage_share",),
        (M7 + "::test_two_equal_contributors_each_take_a_whole_capture_not_half",),
    ),
    Mutation(
        "credit is always undivided, the default arena included",
        CORE,
        CREDIT_RULE,
        ("        credit = np.where(contributed, 1.0, 0.0)",),
        (SPLIT_TEST, UNEQUAL_TEST),
    ),
    Mutation(
        "every living predator counts as a contributor",
        CORE,
        ("        contributed = damage_share > 0.0",),
        (
            "        contributed = (damage_share > 0.0) | (",
            "            world.alive & world.is_predator",
            "        )[:, None]",
        ),
        (
            M7 + "::test_undivided_credit_pays_a_non_contributor_nothing_at_all",
            FREE_RIDER_TEST,
        ),
    ),
    Mutation(
        "carcass_share is hard-coded to a whole carcass",
        CORE,
        ENERGY_RULE,
        ("            damage_share + 1.0 * (1.0 - damage_share),",),
        (WHOLE_CARCASS_TEST, SPLIT_TEST),
    ),
    Mutation(
        "carcass_share is ignored and energy always splits",
        CORE,
        ENERGY_RULE,
        ("            damage_share,",),
        (WHOLE_CARCASS_TEST,),
    ),
    Mutation(
        "captures are credited to every contributor",
        CORE,
        ("        for row in np.argmax(contributions, axis=0):",),
        ("        for row in creditors:",),
        (ROLLOUT_TEST, DEATH_CAUSE_TEST),
    ),
    Mutation(
        "the carcass_share bound is not enforced",
        CORE,
        ("        if not 0.0 <= self.carcass_share <= 1.0:",),
        ("        if False:",),
        (M7 + "::test_a_carcass_share_outside_the_unit_interval_is_refused",),
    ),
    Mutation(
        "undivided credit becomes the default",
        CORE,
        ("    undivided_capture_credit: bool = False",),
        ("    undivided_capture_credit: bool = True",),
        (ABSENT_BLOCK_TEST,),
    ),
    Mutation(
        "a whole carcass becomes the default",
        CORE,
        ("    carcass_share: float = 0.0",),
        ("    carcass_share: float = 1.0",),
        (ABSENT_BLOCK_TEST,),
    ),
    Mutation(
        "an incomplete carcass block is defaulted instead of refused",
        LOADER,
        INCOMPLETE_GUARD,
        ("    if False:",) + INCOMPLETE_GUARD[1:],
        (INCOMPLETE_TEST,),
    ),
    Mutation(
        "the trainer ignores the carcass section of a config",
        MAPPO,
        ('            carcass=_from_mapping(CarcassConfig, raw.get("carcass")),',),
        ("            carcass=CarcassConfig(),",),
        (M7 + "::test_the_committed_default_carries_no_carcass_block", ONE_BLOCK_TEST),
    ),
    Mutation(
        "the arena drops the carcass config the trainer hands it",
        MAPPO,
        ("            traits=config.traits,", "            carcass=config.carcass,"),
        ("            traits=config.traits,",),
        (M7 + "::test_the_carcass_rule_reaches_the_arena_and_the_run_records_it",),
    ),
    Mutation(
        "the reference arm no longer shares the arm's arena",
        SWEEP,
        INTENT_LEVELS,
        (
            "            (MAX_SPEED, 10.0),",
            "            (HARE_PREDATOR_SPEED, HARE_PREY_SPEED),",
        ),
        (ONE_BLOCK_TEST,),
    ),
    Mutation(
        "the strike period is read as the elapsed kill time",
        "scripts/m7_carcass_report.py",
        ('        if infos["predator_0"]["damage_dealt"] > 0.0:',),
        ('        if infos["predator_0"]["damage_dealt"] >= 0.0:',),
        (
            M7 + "::test_the_strike_period_measures_the_cooldown_and_not_one_off_it",
            M7
            + "::test_the_split_is_exactly_neutral_and_undivided_credit_is_exactly_2x",
        ),
    ),
    Mutation(
        "the premise duels report the team payout as one hunter's",
        "scripts/m7_carcass_report.py",
        ('        "my reward per kill": float(paid[0]),',),
        ('        "my reward per kill": float(paid.sum()),',),
        (
            M7
            + "::test_the_split_is_exactly_neutral_and_undivided_credit_is_exactly_2x",
        ),
    ),
    Mutation(
        "the payout counterfactual counts one contributor per kill",
        PROBE,
        ("            paid = standing[world.alive[standing]]",),
        ("            paid = standing[:1]",),
        (PAID_TEST,),
    ),
    Mutation(
        "the credit the arena paid is never read back",
        PROBE,
        (
            "        probe.credit_paid += sum("
            'float(i["capture_credit"]) for i in infos.values())',
        ),
        ("        probe.credit_paid += 0.0",),
        (PAID_TEST,),
    ),
    Mutation(
        "the largest contributor is reported as the minor payee",
        PROBE,
        ("                for rank in np.argsort(-shares)[1:]:",),
        ("                for rank in np.argsort(-shares)[:1]:",),
        (PAID_TEST,),
    ),
    Mutation(
        "a stale payee is one INSIDE the finishing strike cycle",
        PROBE,
        (
            "                    int(world.step) - last_hit[(int(row), int(victim))]",
            "                    > STRIKE_COOLDOWN_STEPS",
        ),
        (
            "                    int(world.step) - last_hit[(int(row), int(victim))]",
            "                    <= STRIKE_COOLDOWN_STEPS",
        ),
        (STALE_TEST,),
    ),
    Mutation(
        "the probe replays every arm under the shipped carcass rule",
        PROBE,
        ("        carcass=resolve_carcass_config(run),",),
        ("        carcass=None,",),
        (ARENA_TEST,),
    ),
    Mutation(
        "the probe replays every arm under the shipped traits",
        PROBE,
        ("        traits=resolve_traits_config(run),",),
        ("        traits=None,",),
        (ARENA_TEST,),
    ),
    Mutation(
        "the probe replays every arm under the shipped metabolism",
        PROBE,
        ("        metabolism=resolve_metabolism_config(run),",),
        ("        metabolism=None,",),
        (ARENA_TEST,),
    ),
    # The FIFTH resolved block, one line above the three cases beside it, and the one
    # that went uncovered longest. ``build_env`` resolves the arena itself, and nothing
    # checked it: replacing this line with the shipped block left the committed suite
    # reporting 430 passed. The cause was not a missing assertion but a
    # missing *arm* -- every run the arena test named shared ``env`` with the shipped
    # default, so resolving and defaulting were the same operation. Closed by committing
    # ``m4_time_t400`` (``max_cycles`` 400 against 200) as a fixture and asserting
    # ``environment.max_cycles`` in ARENA_TEST.
    #
    # **``env`` gets TWO cases, because the block can be lost in two different ways.**
    # The FIELD case below builds the arena at the shipped episode length while the
    # run's own config says 400 -- the exact corruption described above. The RESOLVER
    # case after it deletes the ``resolve_env_config(run)`` call outright and loads the
    # shipped block instead, which is the whole-substitution form. Neither subsumes the
    # other: a field can be pinned to a constant while the resolver call still stands,
    # and the call can go while every field name survives.
    #
    # **An objection worth recording here, because it is wrong.** The whole-resolver
    # form looks unwritable: ``build_env`` has no ``EnvConfig`` or ``TrainerConfig`` in
    # scope, so a substitution appears to raise ``NameError`` and be caught for the
    # wrong reason. It does not -- the form takes one inline import, and it measures
    # CAUGHT by ARENA_TEST, the assertion written for this behaviour, with no import
    # error anywhere in the run. The rule that a mutation caught by the wrong assertion
    # is evidence about that assertion and nothing else is satisfied here, not dodged.
    Mutation(
        "the probe replays every arm at the shipped episode length",
        PROBE,
        (
            "        max_cycles=config.max_cycles,",
            "        arena_size=config.arena_size,",
            '        render_mode="rgb_array" if render else None,',
        ),
        (
            "        max_cycles=200,",
            "        arena_size=config.arena_size,",
            '        render_mode="rgb_array" if render else None,',
        ),
        (ARENA_TEST,),
    ),
    # The resolver CALL, not one of its fields. ``resolve_env_config(run)`` appears six
    # times in the probe, so the anchor reaches the ``return ApexMatrixEnv(`` on the
    # next line to name the one inside ``build_env``; a bare one-line anchor matches
    # six times and the audit would report ANCHOR MISSED rather than run.
    Mutation(
        "the probe builds every arena from the shipped env block",
        PROBE,
        (
            "    config = resolve_env_config(run)",
            "    return ApexMatrixEnv(",
        ),
        (
            "    from src.algorithms.mappo import TrainerConfig as _TC",
            "",
            '    config = _TC.load("configs/default.yaml").env',
            "    return ApexMatrixEnv(",
        ),
        (ARENA_TEST,),
    ),
    Mutation(
        "carcass_lean is put back on the dial axis",
        SWEEP,
        ('        off_chain=("carcass_lean",),',),
        ("        off_chain=(),",),
        (AXIS_TEST,),
    ),
)


def _read(path: str) -> str:
    """Return a file's exact bytes as text, line endings preserved."""
    with open(path, newline="", encoding="utf-8") as handle:
        return handle.read()


def _write(path: str, text: str) -> None:
    """Write text back with whatever line endings it already carries."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        handle.write(text)


def _clear_pycache() -> None:
    """Remove every ``__pycache__`` directory in the tree, ``.git`` excepted.

    A mutation that preserves a file's byte length can be served
    **stale bytecode**, and that has produced a false SURVIVED twice in this project's
    history. The clear runs before the suite and again after the revert, so neither the
    sabotaged run nor the next one inherits the other's cache.
    """
    for cache in Path(".").rglob("__pycache__"):
        if ".git" in cache.parts:
            continue
        shutil.rmtree(cache, ignore_errors=True)


def apply_and_run(mutation: Mutation) -> tuple[str, str]:
    """Sabotage one behaviour, run the WHOLE suite, then restore the file exactly.

    **The whole suite, not the tests the mutation names, and here is
    why.** Five of thirteen Milestone 9 mutations once survived a per-file run: a
    sabotage can be invisible to the test written for it and caught by one written for
    something else, and a per-file run cannot tell that case from a mutation nothing
    notices at all. ``-x`` is gone for the same reason: stopping at the first failure
    hides how much of the suite the sabotage actually reached.

    ``mutation.tests`` is still load-bearing. It records which assertion is *supposed*
    to catch the case, and the detail line reports how many of those named tests were
    among the failures -- so "caught, but not by the test written for it" stays visible
    instead of being rounded up to CAUGHT.

    The file is restored in a ``finally`` and the restoration asserted byte for byte, so
    an interrupted run cannot leave a sabotage on disk.
    """
    original = _read(mutation.path)
    joiner = "\r\n" if "\r\n" in original else "\n"
    needle = joiner.join(mutation.before)
    patch = joiner.join(mutation.after)
    found = original.count(needle)
    if found != 1:
        return "ANCHOR MISSED", f"{found} matches for {mutation.before[0]!r}"
    _write(mutation.path, original.replace(needle, patch))
    try:
        _clear_pycache()
        # NESTED-RUN MARKER, load-bearing rather than tidy. The suite contains a
        # round-trip test that calls this function, so without a marker that test
        # would re-enter here from inside its own subprocess and recurse without
        # bound -- one pytest process per level. A test that shells out to the audit
        # checks this and steps aside; every ordinary run of the suite has it unset
        # and runs the test normally. Scoped to the child process only.
        child_env = {**os.environ, "APEX_MUTATION_AUDIT": "1"}
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/",
                "-q",
                "--no-header",
                "-rf",
                "--tb=no",
                "-p",
                "no:cacheprovider",
            ],
            capture_output=True,
            text=True,
            check=False,
            env=child_env,
        )
    finally:
        _write(mutation.path, original)
        assert _read(mutation.path) == original, f"failed to revert {mutation.path}"
        _clear_pycache()
    failed = {
        line.split()[1].split("[")[0]
        for line in result.stdout.splitlines()
        if line.startswith("FAILED ") and len(line.split()) > 1
    }
    named = sum(test in failed for test in mutation.tests)
    counts = [line for line in result.stdout.splitlines() if " in " in line]
    summary = counts[-1].strip() if counts else result.stdout[-120:]
    return (
        _verdict(result.returncode, named),
        f"{summary}  [named {named}/{len(mutation.tests)}]",
    )


def _verdict(returncode: int, named: int) -> str:
    """Decide the verdict on the NAMED tests, never on the bare return code.

    This rule governs every audit in this repository, because M7, M8 and M9 all run
    through this function. Once :func:`apply_and_run` began running the whole suite
    without ``-x``, "the suite went red" stopped meaning "this sabotage was caught":
    **any unrelated failure converts a survivor into a CAUGHT**, and the record then
    reports coverage that does not exist. It has happened in practice -- one case in 38
    whole-suite runs scored CAUGHT with ``named 0/1`` and passed 405 on five re-runs --
    and the same misreading is just as easy to make by hand when reading the output.

    Three outcomes, and the middle one is the point:

    * ``named >= 1`` -- **CAUGHT**. A test written for this behaviour failed because of
      it, which is the only evidence the audit was ever after.
    * ``returncode != 0`` with ``named == 0`` -- **INCONCLUSIVE**. Something failed and
      it was not the assertion under test. That is a dirty baseline or a second defect,
      and calling it CAUGHT is how an audit launders one failure into another's
      evidence.
      It is **never** folded into a "0 survived" total; :func:`main` counts it apart.
    * ``returncode == 0`` -- **SURVIVED**. The sabotage was invisible to the suite.
      Reachable **only for a mutation whose anchor is not registered**: with the anchor
      fence in place, ``test_every_mutation_anchor_matches_its_file_exactly_once``
      fails for as long as a registered anchor sits on disk in sabotaged form, so a
      registered case can never return 0 and a real survivor arrives here as
      INCONCLUSIVE instead. That is why "0 survived" alone proves nothing and the
      load-bearing half of :func:`main`'s totals line is "0 inconclusive or
      anchor-missed".
    """
    if named >= 1:
        return "CAUGHT"
    return "INCONCLUSIVE" if returncode else "SURVIVED"


def main(mutations: tuple[Mutation, ...] = MUTATIONS) -> int:
    """Run every mutation and return non-zero if any of them survived.

    The list is a parameter so a later milestone's audit can supply its own without
    copying the apply/restore sequence, which is the part that must not be rewritten:
    an interrupted run that left a sabotage on disk is worse than no audit at all.
    ``scripts/m8_mutation_audit`` is the first caller to pass one.
    """
    width = max(len(mutation.label) for mutation in mutations)
    survivors = 0
    unresolved = 0
    for mutation in mutations:
        verdict, detail = apply_and_run(mutation)
        survivors += verdict == "SURVIVED"
        unresolved += verdict in ("INCONCLUSIVE", "ANCHOR MISSED")
        print(f"{mutation.label:<{width}}  {verdict:<14}  {detail}", flush=True)
    print()
    # INCONCLUSIVE is reported apart from both totals and never rounded into either.
    # Folding it into "0 survived" is precisely the laundering R1 exists to stop, and
    # folding it into the survivor count would call a dirty baseline an untested
    # behaviour. It is its own outcome and it fails the run.
    print(
        f"{len(mutations)} mutations, {survivors} survived, {unresolved} inconclusive "
        "or anchor-missed. A survivor is a vacuous test, not a passing one; an "
        "inconclusive is no evidence either way and must be re-run against a clean "
        "baseline."
    )
    return 1 if survivors or unresolved else 0


if __name__ == "__main__":
    sys.exit(main())
