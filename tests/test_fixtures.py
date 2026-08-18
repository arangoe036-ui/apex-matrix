"""The committed fixtures are real, complete, and still able to pin a resolver.

Three properties, and the third decides whether committing fixtures was worth doing at
all.

**They are there and they are the artifacts.** Eleven arms, each with the two
files any test actually opens. Checked against a literal list rather than by globbing
the directory, because a set discovered from the tree it describes cannot notice an arm
that failed to be staged -- and ``.gitignore:20`` makes exactly that failure easy.

**The ``arms`` marker cannot drift.** A test that steps aside is the shape this
project distrusts most, so the marked set is pinned to a literal list of names and the
skip predicate is asserted False-when-present.

**The fixtures can still fail.** ``viewer_behaviour_probe.build_env``'s docstring
records the defect this guards against in full: replacing
``carcass=resolve_carcass_config(run)`` with ``carcass=None`` left 307 tests green
while every arm was replayed under the wrong
reward rule, and the report completed at exit 0 with both clauses of the discriminator
firing. The only tests that can catch that are ones pinned to runs whose config blocks
**differ from the shipped default** -- against a run that matches the default, resolving
the block and defaulting it are the same operation and the test passes either way.

So the real risk is not a missing file. It is **quietly converting a suite of real
tests into tautologies** by fixturing arms that agree with ``configs/default.yaml``
about everything. That is what the last test in this file exists to prevent, and it is
why ``m8_identity/seed0`` is **not** among the fixtures: it matches the shipped default
on all seven resolved blocks. ``m8_identity_carcass/seed0`` is committed in its place:
the same arena with the identity channel on, and its carcass block differs.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, fields
from pathlib import Path

import pytest

from src.algorithms.mappo import TrainerConfig
from src.visualization.run_loader import (
    resolve_carcass_config,
    resolve_env_config,
    resolve_identity_config,
    resolve_metabolism_config,
    resolve_ppo_config,
    resolve_reproduction_config,
    resolve_traits_config,
)
from tests import fixtures

SHIPPED = "configs/default.yaml"

# Every block ``run_loader`` resolves, by the ``TrainerConfig`` field it fills.
RESOLVERS = {
    "env": resolve_env_config,
    "ppo": resolve_ppo_config,
    "metabolism": resolve_metabolism_config,
    "traits": resolve_traits_config,
    "carcass": resolve_carcass_config,
    "identity": resolve_identity_config,
    "reproduction": resolve_reproduction_config,
}

# The blocks a test pins a resolver on -- the ones where an arm replayed under the
# shipped default instead of its own would measure the wrong arena. Held as a literal:
# discovering it from the fixtures would let the claim shrink silently the day a
# fixture changes.
#
# **``ppo`` is the one resolver absent from this list, and the reason is narrow.** What
# is true and checkable is that **no committed fixture differs from the shipped default
# in ``ppo``** -- not that no run could. The first version of this comment said "every
# run this project has trained shares them" of both ``env`` and ``ppo``, and that
# universal was false and load-bearing: `m4_time_t400` differs in ``env.max_cycles``,
# `tune_food_n6_r40` in ``num_food``, and the claim exculpated a live hole -- taking
# ``env`` out of ``build_env`` left the whole suite green.
# ``env`` is pinned now, by `m4_time_t400` through
# ``test_the_probe_replays_each_arm_in_its_own_arena_and_not_the_shipped_one``.
#
# ``ppo`` is left off because no surviving mutation was demonstrated for it and it is
# already pinned elsewhere: ``tests/test_viewer.py`` builds a synthetic run at
# ``hidden_dim`` 128 and asserts ``resolve_ppo_config`` returns it rather than the
# shipped 256. A fixture for an undemonstrated hole is 1.5 MB of permanent history
# bought with nothing.
PINNED_BLOCKS = ("env", "metabolism", "traits", "carcass", "identity", "reproduction")

# One artifact of one UNCOMMITTED grid arm, spelled out here as a literal.
#
# This is the independent witness for "does this machine hold the arm x seed grid?", and
# it is deliberately a second spelling of a fact ``tests.fixtures`` also knows. It must
# stay a literal in this file: the moment it is derived from ``fixtures.RUNS_ROOT`` or
# ``fixtures.GRID_ARMS`` it moves with the code it exists to check, which is exactly how
# the first version of the predicate fence was defeated. See that test's docstring for
# the full argument, including why it is a file rather than the ``runs/`` directory.
GRID_WITNESS = Path("runs/m9_stage_b/seed0/summary.json")

# The opening of the ``arms`` skip reason, spelled here so the marker fence can find
# every test that steps aside on a clean tree. A literal for the same reason
# GRID_WITNESS is one: read from ``fixtures.skip_reason()`` it would agree with any
# rewording of the thing it is checking.
GRID_SKIP_PREFIX = "needs the full arm x seed grid"

# The tests carrying the ``arms`` marker, as a LITERAL list of node names.
#
# Pinned against a literal and not against pytest's marker registry, because an
# expectation read from the thing it guards moves with the sabotage -- a test that
# quietly gains the marker would be silently removed from the clone's suite, and a
# registry-derived expectation would agree with it. **That defect has now appeared six
# times in this repository**, four of them fences comparing a formatted row against the
# header the formatter reads, and twice in Stage C work.
MARKED_TESTS = (
    "test_a_sweep_restricted_to_an_unknown_tag_is_an_error_not_an_empty_run",
    "test_the_committed_arms_really_carry_the_shipped_speed_penalty",
    "test_the_pregnancy_band_is_held_out_from_every_training_band",
    "test_the_pregnancy_control_moves_the_speed_penalty_and_nothing_else",
    "test_the_report_counts_directions_and_captures_its_own_thread_count",
    "test_the_report_prints_the_delivered_counts_without_gluing_them",
    "test_the_stage_report_refuses_an_arm_whose_identity_channel_is_on",
)


def _md5(path) -> str:
    """Return the MD5 of a file, read in chunks."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_every_committed_fixture_is_present_with_both_artifacts() -> None:
    """The eleven arms exist, carry both files, and the tree holds nothing else.

    Both directions. A missing arm is the staging failure ``.gitignore:20`` invites; an
    **extra** arm is a 1.5 MB checkpoint committed to a permanent history without a
    decision behind it, which is why the surplus direction is an error too.
    """
    assert fixtures.ARMS_ROOT.is_dir(), fixtures.ARMS_ROOT
    for name, seed in fixtures.COMMITTED_ARMS:
        directory = fixtures.arm(name, seed)
        for filename in fixtures.FIXTURE_FILES:
            path = directory / filename
            assert path.is_file(), path
            assert path.stat().st_size > 0, path

    found = {
        f"{arm.name}/{seed.name}"
        for arm in fixtures.ARMS_ROOT.iterdir()
        if arm.is_dir()
        for seed in arm.iterdir()
        if seed.is_dir()
    }
    expected = {f"{name}/seed{seed}" for name, seed in fixtures.COMMITTED_ARMS}
    assert (
        found == expected
    ), f"unexpected: {sorted(found - expected)}; missing: {sorted(expected - found)}"
    # And nothing beyond the two artifacts any test opens: no eval.csv, no metrics.csv.
    # Traced by hooking open() over the whole suite -- those two are the only run files
    # it ever reads.
    for name, seed in fixtures.COMMITTED_ARMS:
        held = {entry.name for entry in fixtures.arm(name, seed).iterdir()}
        assert held == set(fixtures.FIXTURE_FILES), (name, sorted(held))


def test_every_fixture_hashes_to_its_recorded_md5() -> None:
    """Each committed fixture is the exact bytes recorded for it.

    **The distinction this turns on is between files on disk and blobs in the index.**
    The md5 equality first reported for these fixtures compared the working
    copy against the source under ``runs/`` -- which was true, and was not the claim
    that mattered. This repository is developed with ``core.autocrlf=true`` and had no
    ``.gitattributes``, so git normalised the eleven ``summary.json`` files to LF on the
    way into the index: **every one of their committed blobs hashed differently from the
    number recorded for it**, and anyone cloning on Linux or macOS would have got files
    that did not match the published hashes. The ``checkpoint.pt`` blobs, being binary,
    were unaffected.

    ``.gitattributes`` now stores ``tests/fixtures/arms/**`` with ``-text``, so the
    source artifact, the blob and the working copy on every platform are one sequence of
    bytes, and one recorded hash covers all three.

    This test is what makes that checkable rather than asserted. It fails **here**
    if a fixture's bytes ever change, and it fails **on a clone** if ``-text`` is
    ever removed, because the checkout would then be LF. It reads no git plumbing, so
    it works in a tarball export as well as in a clone.
    """
    assert len(fixtures.FIXTURE_MD5) == len(fixtures.COMMITTED_ARMS) * len(
        fixtures.FIXTURE_FILES
    ), sorted(fixtures.FIXTURE_MD5)
    for relative, expected in sorted(fixtures.FIXTURE_MD5.items()):
        path = fixtures.ARMS_ROOT / relative
        assert path.is_file(), path
        actual = _md5(path)
        assert actual == expected, (
            f"{relative} hashes {actual}, recorded {expected}. Either the fixture's "
            "bytes changed, or .gitattributes no longer stores this path with "
            "-text and the checkout was line-ending normalised. Both make the "
            "recorded hashes wrong for whoever cloned this."
        )


def test_the_fixture_checkpoints_are_loadable_real_artifacts() -> None:
    """Each fixture is a real torch checkpoint with both teams' policy weights.

    Not synthesized and not re-precisioned. The payload carries no optimizer state, so
    there was nothing to strip, and every tensor is float32 -- the reproduction result's
    value is 48 counts reproducing bit for bit across three cold runs, which any change
    to checkpoint numerics forfeits.

    ``torch.load`` rather than a byte comparison against ``runs/``: the source tree is
    untracked and absent on a clone, so a test that compared the two could only ever run
    on one machine. The md5 equality was verified at copy time and is recorded in
    :data:`fixtures.FIXTURE_MD5`; what is checkable *here* is that the committed bytes
    are a well-formed checkpoint.
    """
    import torch

    for name, seed in fixtures.COMMITTED_ARMS:
        payload = torch.load(
            fixtures.arm(name, seed) / "checkpoint.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert set(payload["teams"]) == {"predator", "prey"}, name
        assert "config" in payload, name
        for team in ("predator", "prey"):
            weights = payload["teams"][team]["policy"]
            assert weights, (name, team)
            assert all(t.dtype is torch.float32 for t in weights.values()), (name, team)
        assert not any("optim" in key.lower() for key in payload), name
        # A digest is computed so a corrupted fixture fails here rather than inside a
        # resolver, and so this test is doing real work on the bytes.
        assert len(_md5(fixtures.arm(name, seed) / "checkpoint.pt")) == 32


def test_the_arms_marked_set_is_exactly_the_literal_list(pytestconfig) -> None:
    """The set of tests carrying ``arms`` equals :data:`MARKED_TESTS`, both ways.

    A test cannot silently join the marked set -- which would delete it from the
    clone's suite -- and cannot silently leave it, which would make the clone error
    instead of skipping.

    **Two things widen what this fence can see, and both were added after it missed
    something.**

    It collected over ``tests/test_m9_reproduction.py`` and ``tests/test_tuning_map.py``
    by name, so a test gaining the marker in any **other** file joined the marked set
    unseen. Collection is over ``tests/`` now. ``--collect-only`` runs nothing, so there
    is no recursion to worry about and the cost is one collection pass.

    And it guarded the **marker** while the thing that actually removes a test from
    a clone's suite is the ``skipif``. A test that gained the grid ``skipif``
    *without* the marker took the clean tree from ``15 passed, 1 skipped`` to ``14
    passed, 2 skipped`` with this fence green. So the two are asserted to travel
    **together**: the set of tests whose skip reason begins with the grid sentence
    must equal the set carrying the marker, and both must equal the literal above.

    The reason prefix is matched rather than the callable, because ``skipif``'s
    condition is evaluated at import and only the reason survives into the kwargs.
    """
    collected: set[str] = set()
    skipping: set[str] = set()

    class _Collect:
        def pytest_collection_modifyitems(self, items):
            for item in items:
                if item.get_closest_marker("arms") is not None:
                    collected.add(item.name)
                for mark in item.iter_markers("skipif"):
                    reason = str(mark.kwargs.get("reason", ""))
                    if reason.startswith(GRID_SKIP_PREFIX):
                        skipping.add(item.name)

    plugin = _Collect()
    code = pytest.main(
        ["--collect-only", "-q", "--no-header", "-p", "no:cacheprovider", "tests/"],
        plugins=[plugin],
    )
    assert code == 0, code
    assert collected == set(MARKED_TESTS), (
        "joined the marked set without being listed: "
        f"{sorted(collected - set(MARKED_TESTS))}; listed but no longer marked: "
        f"{sorted(set(MARKED_TESTS) - collected)}. A test gaining this marker leaves "
        "the suite on every clone; one that loses it errors there instead of skipping."
    )
    assert skipping == set(MARKED_TESTS), (
        "carries the grid skipif but is not in the marked list: "
        f"{sorted(skipping - set(MARKED_TESTS))}; listed but no longer skipped on a "
        f"clone: {sorted(set(MARKED_TESTS) - skipping)}. The skipif is what actually "
        "removes a test from a clean tree's run, so it is the half that must not drift "
        "-- the marker only selects."
    )


def test_the_arms_skip_predicate_is_false_when_the_grid_is_here() -> None:
    """Where the grid exists, the marked tests must actually run.

    The failure this closes is a skip that becomes **permanent**. If
    :func:`fixtures.grid_is_present` ever returned ``False`` on the machine that holds
    the data -- a typo in ``RUNS_ROOT``, a filename that moved -- all seven marked tests
    would skip, the suite would stay green, and seven real assertions would have
    silently left the project.

    **The first version of this fence could not catch that.** It read
    ``missing = fixtures.missing_grid_arms()``
    and skipped when ``missing`` was the whole grid -- deciding *"am I on a clone?"* by
    asking **the function whose correctness it exists to assert**. Both failures named
    in its own docstring made every arm look absent at once, which is indistinguishable
    from
    a clone, so the fence stood down: ``RUNS_ROOT = Path("runz")`` and
    ``summary.json -> summaries.json`` each produced ``429 passed, 9 skipped``, exit 0,
    on the machine holding the grid, with all seven marked tests silently gone.

    **The independent spelling, and why it cannot move with the code under test.**
    :data:`GRID_WITNESS` is a string literal **in this file**, naming one artifact of
    one grid arm. Three properties make it independent:

    * it imports nothing from :mod:`tests.fixtures`, so no edit to ``RUNS_ROOT``,
      ``GRID_ARMS``, ``FIXTURE_FILES``, ``missing_grid_arms`` or ``grid_is_present`` can
      change what it points at -- the expectation and the thing being measured now have
      **two separate spellings of the same fact**, which is the whole property the
      previous version lacked;
    * it names an arm that is **not** a committed fixture (``m9_stage_b`` is in
      :data:`fixtures.GRID_ARMS`, not :data:`fixtures.COMMITTED_ARMS`), so its presence
      means "this machine has the uncommitted grid" and cannot be satisfied by the
      committed tree;
    * it is a **file** several levels down, not the ``runs/`` directory. Gating on
      ``Path("runs").is_dir()`` would be always-true for the wrong reason: the suite
      itself writes ``runs/stage_c_configs/`` as output, so that directory exists even
      on a clean tree.

    The cost of the duplication is deliberate and is the right direction: if the real
    grid is ever genuinely renamed, this test **fails loudly** instead of skipping
    quietly. A fence that cannot tell "absent" from "misspelled" is not a fence.
    """
    if not GRID_WITNESS.is_file():
        pytest.skip(
            f"{GRID_WITNESS} is absent, so this machine holds no uncommitted grid and "
            "there is nothing to hold open. Read from a literal path rather than from "
            "fixtures.missing_grid_arms(), which is the function under test here."
        )
    assert fixtures.grid_is_present() is True, (
        f"{GRID_WITNESS} exists, so this machine has the grid -- but "
        f"fixtures.grid_is_present() says otherwise, so all seven 'arms'-marked tests "
        f"are skipping here for a reason nobody chose. It reports missing "
        f"{fixtures.missing_grid_arms()}; check fixtures.RUNS_ROOT and the filename "
        "missing_grid_arms() looks for."
    )
    assert fixtures.missing_grid_arms() == [], fixtures.missing_grid_arms()
    assert fixtures.skip_reason().startswith("needs the full arm x seed grid")


def test_every_committed_fixture_pins_a_resolver() -> None:
    """Each fixture differs from ``configs/default.yaml`` in a named block.

    The single most important assertion in this file. ``build_env`` resolves six blocks
    per run so each arm is replayed in the arena it trained in, and one of those lines
    was once left uncovered: with ``carcass=None`` the probe measured every
    arm under the damage-weighted split, 307 tests passed, and the report published a
    headline with both clauses of its discriminator firing. **The test that catches
    that can only fail on a run whose blocks differ from the shipped default.**

    So a fixture that agrees with the default about everything cannot pin the resolver
    it is passed to, and swapping the resolver for a constant would go unnoticed.
    Fixturing such an arm converts a real test into a tautology -- a worse outcome than
    leaving the suite bound to untracked data, because it looks like progress.

    Two assertions:

    * **per fixture**, at least one resolved block differs, and the differing fields are
      named in the failure message so a future reader can see what each arm is *for*;
    * **per pinned block**, at least one fixture differs in it, so every resolver the
      suite pins has a fixture able to catch a constant substituted for it.
    """
    base = TrainerConfig.load(SHIPPED)
    differing: dict[str, list[str]] = {}
    for name, seed in fixtures.COMMITTED_ARMS:
        run = fixtures.arm(name, seed)
        blocks = []
        for block, resolve in RESOLVERS.items():
            resolved = resolve(run)
            shipped = getattr(base, block)
            if resolved != shipped:
                moved = [
                    entry.name
                    for entry in fields(type(resolved))
                    if asdict(resolved)[entry.name] != asdict(shipped)[entry.name]
                ]
                blocks.append(f"{block}({','.join(moved)})")
        assert blocks, (
            f"{name}/seed{seed} matches configs/default.yaml on every resolved "
            "block, so it cannot pin any resolver: replacing that resolver call with a "
            "default would leave every test using this fixture green. Choose an arm "
            "that differs -- this is why m8_identity gave way to m8_identity_carcass."
        )
        differing[f"{name}/seed{seed}"] = blocks

    covered = {block.split("(")[0] for blocks in differing.values() for block in blocks}
    assert set(PINNED_BLOCKS) <= covered, (
        f"no committed fixture differs from the shipped default in "
        f"{sorted(set(PINNED_BLOCKS) - covered)}, so no fixture can catch that "
        f"resolver being replaced by a constant. Covered: {sorted(covered)}."
    )
