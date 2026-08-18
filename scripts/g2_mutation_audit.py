"""Break the suite's reproducibility guarantees on purpose, and check a test notices.

A green suite is evidence of nothing until it has been made to fail on purpose, and
these failure modes are unusually quiet, because **every one of them makes the suite
greener rather than redder**:

* a test that gains the ``arms`` marker leaves the suite on every clone, and nothing
  about the remaining run looks wrong;
* a skip predicate stuck at "absent" makes seven real assertions step aside on the
  machine that *does* hold the data, and the run still reports success;
* an arm dropped from the committed list stops being checked for presence, so the day it
  fails to stage, the failure surfaces twenty frames away inside a resolver.

That is the shape this project distrusts most, and none of the three shows in a pass
count. The machinery -- :class:`~scripts.m7_mutation_audit.Mutation`, the apply/restore
sequence, the byte-for-byte revert in a ``finally``, the ``__pycache__`` clear between
cases, and the verdict on the NAMED test rather than the return code -- is Milestone 7's
and is imported rather than copied.

``SURVIVED`` in the output is a failing audit: the sabotage was invisible to the suite,
which is the same thing as the behaviour being untested.

Run: ``python -m scripts.g2_mutation_audit``
"""

from __future__ import annotations

import sys

from scripts.m7_mutation_audit import Mutation, main

FIXTURES = "tests/fixtures/__init__.py"
TUNING = "tests/test_tuning_map.py"
G2 = "tests/test_fixtures.py"

MARKED_SET_TEST = G2 + "::test_the_arms_marked_set_is_exactly_the_literal_list"
PREDICATE_TEST = G2 + "::test_the_arms_skip_predicate_is_false_when_the_grid_is_here"
PRESENCE_TEST = G2 + "::test_every_committed_fixture_is_present_with_both_artifacts"

MUTATIONS = (
    Mutation(
        "a test drops out of the arms-marked set, leaving the clone's suite silently",
        TUNING,
        (
            "@pytest.mark.arms",
            "@pytest.mark.skipif("
            "not fixtures.grid_is_present(), reason=fixtures.skip_reason())",
            "def test_a_sweep_restricted_to_an_unknown_tag_is_an_error_not_an_"
            "empty_run() -> None:",
        ),
        (
            "def test_a_sweep_restricted_to_an_unknown_tag_is_an_error_not_an_"
            "empty_run() -> None:",
        ),
        (MARKED_SET_TEST,),
    ),
    Mutation(
        "the arms skip predicate is inverted, so marked tests skip where data exists",
        FIXTURES,
        ("    return not missing_grid_arms()",),
        ("    return bool(missing_grid_arms())",),
        (PREDICATE_TEST,),
    ),
    Mutation(
        "an arm leaves the committed list while its files stay in the tree",
        FIXTURES,
        ('    ("m3d_cost_c000", 0),',),
        ('    # ("m3d_cost_c000", 0),',),
        (PRESENCE_TEST,),
    ),
    # The sabotage that DEFEATED the first version of the predicate fence, kept
    # because it is the one that found the hole. A one-token typo in the run
    # root makes every grid arm look absent at once, which the old fence could not
    # tell from a clone -- it asked ``missing_grid_arms()``, the function under
    # test, and stood down. It reported ``429 passed, 9 skipped``, exit 0, with all
    # seven marked tests gone. The fence now decides presence from a literal path
    # of its own, so this dies.
    Mutation(
        "the fixtures run root is misspelled, so every grid arm looks absent at once",
        FIXTURES,
        ('RUNS_ROOT = Path("runs")',),
        ('RUNS_ROOT = Path("runz")',),
        (PREDICATE_TEST,),
    ),
    # The second failure the old fence's own docstring named, and it also survived:
    # the artifact filename the presence check looks for. Same shape, different
    # token, and registered separately because the two live in different functions
    # -- a fix to one spelling says nothing about the other.
    Mutation(
        "the presence check looks for a filename no run has",
        FIXTURES,
        ('        if not (grid_arm(name, seed) / "summary.json").is_file()',),
        ('        if not (grid_arm(name, seed) / "summaries.json").is_file()',),
        (PREDICATE_TEST,),
    ),
)


if __name__ == "__main__":
    sys.exit(main(MUTATIONS))
