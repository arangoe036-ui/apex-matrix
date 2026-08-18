"""Committed trained arms, so the test suite does not depend on untracked data.

Every run this project has ever trained lives under ``runs/``, which is gitignored
(``.gitignore:20``) and has never been in version control -- so a suite that reads it
passes only for the one machine that produced it. Eleven arms are committed here, byte
for byte, and the default suite reads these instead.

**These are real trained checkpoints, copied and md5-verified.** Not synthesized, not
re-precisioned, not shrunk. A fixture that is not the artifact is not a fixture: the
payload is ``teams -> {predator, prey} -> policy`` at 900 KB of float32 per team with
**no optimizer state**, so there was nothing to strip, and reducing precision would
forfeit the one property the reproduction result rests on -- 48 counts reproducing bit
for bit across three cold runs.

**Why the directory is called ``arms`` and must never be called ``runs``.**
``.gitignore:20`` is ``runs/`` with no leading slash, so git matches it **at any
depth**: ``git check-ignore -v tests/fixtures/runs/m6_intent/seed0/checkpoint.pt``
reports that rule as the match. A fixture tree named ``runs`` anywhere would be
silently ignored -- it would look committed, a clone would not have it, and the failure
would surface as a puzzling test error rather than as a staging error.
``tests/fixtures/arms/`` is not ignored. Narrowing the ignore rule to ``/runs/`` was
rejected: it risks un-ignoring the real **175 MB** tree -- 656 files, 174,764,822 bytes,
measured 2026-08-16. (That is MB, not ``du -sh``'s ``169M``, which is MiB with block
padding -- two conventions for one tree, so the unit is spelled out here rather than
left to be re-derived and disagreed with.)

**What is here and what is not.** Only ``checkpoint.pt`` and ``summary.json``, because
tracing every file the suite opens shows those are the only two any test reads from a
run *directory* -- nothing reads ``eval.csv`` or ``metrics.csv`` from one. Seven further
directories (``m9_stage_a`` seeds 1-2, ``m9_stage_b`` seeds 0-2, ``m3d_cost_c000`` seeds
1-2) are **not** committed; the handful of tests that need a whole arm x seed grid carry
the ``arms`` marker and skip where the grid is absent. See :data:`GRID_ARMS`.

**The suite needs no ``runs/`` INPUT, and it does create ``runs/`` OUTPUT.**
``scripts.c1_stage_c.write_arm`` writes generated configs to ``runs/stage_c_configs/``
and a Stage C test drives it, so a clean tree ends a run with a ``runs/`` directory that
it made itself. Self-sufficiency is unaffected -- nothing is *read* from there -- but
the two must not be conflated, and in particular a presence check must never gate on
``Path("runs").is_dir()``, which is true even on a clone for that reason.

**Scripts still read ``runs/``.** They are tools that operate on real runs and they are
unchanged. Where a test drives a script whose run root is a module constant, the test
monkeypatches that constant at :data:`ARMS_ROOT` rather than teaching the script about
fixtures.
"""

from __future__ import annotations

from pathlib import Path

# The one place that knows where fixtures live.
ARMS_ROOT = Path(__file__).resolve().parent / "arms"

# The real, untracked tree. Named here so the marked tests have one definition of it
# too, and so nothing has to spell "runs" a second time.
RUNS_ROOT = Path("runs")

# The eleven committed arms, as a literal. Written out rather than found by globbing
# ``ARMS_ROOT``: a set read from the directory it is meant to describe cannot notice an
# arm that failed to be staged, which is precisely the failure mode ``.gitignore:20``
# creates. ``test_every_committed_fixture_is_present_with_both_artifacts`` asserts the
# directory matches this list in both directions, and
# ``test_every_committed_fixture_pins_a_resolver`` asserts each entry still differs from
# ``configs/default.yaml`` in a block some resolver reads.
COMMITTED_ARMS: tuple[tuple[str, int], ...] = (
    ("m3d_cost_c000", 0),
    ("m4_time_t400", 0),
    ("m5_hare_fast", 0),
    ("m5_hare_fasthide", 0),
    ("m6_intent", 0),
    ("m6_intent_fast", 0),
    ("m7_carcass", 0),
    ("m7_carcass_lean", 0),
    ("m8_identity_carcass", 0),
    ("tune_capture_e100", 0),
    ("m9_stage_a", 0),
)

# The artifacts each committed arm carries, and the only two any test opens.
FIXTURE_FILES: tuple[str, ...] = ("checkpoint.pt", "summary.json")

# The arm x seed directories a few tests need in full and that are NOT committed. Under
# ``runs/`` on the machine that trained them; absent on a clone, where the tests that
# need them skip. Held as a literal for the same reason ``COMMITTED_ARMS`` is.
GRID_ARMS: tuple[tuple[str, int], ...] = (
    ("m9_stage_a", 1),
    ("m9_stage_a", 2),
    ("m9_stage_b", 0),
    ("m9_stage_b", 1),
    ("m9_stage_b", 2),
    ("m3d_cost_c000", 1),
    ("m3d_cost_c000", 2),
)


# The md5 of every committed fixture byte-for-byte, as a literal.
#
# Holding the hashes here makes them **verifiable by the suite** instead of by a command
# someone ran once.
# Three facts collapse into one number because ``.gitattributes`` stores these paths
# with ``-text``: the source artifact under ``runs/``, the committed blob, and the
# working copy on any platform are the same bytes. Before that attribute existed the
# eleven ``summary.json`` blobs were normalised to LF on the way into the index, so
# their blob hashes differed from these -- which would have failed for anyone cloning on
# Linux or macOS, the audience a published repository has.
#
# A literal, not a digest computed from the tree: an expectation derived from the files
# it checks cannot notice them changing.
FIXTURE_MD5: dict[str, str] = {
    "m3d_cost_c000/seed0/checkpoint.pt": "dd047e4a758971e8655c91c8cf0cd6b4",
    "m3d_cost_c000/seed0/summary.json": "c72ec53de65f57cffc1861d4590c0869",
    "m4_time_t400/seed0/checkpoint.pt": "9e89dc6ba801701083d20970cd2d5c6b",
    "m4_time_t400/seed0/summary.json": "554cda910cbc0e3ea63be7e94feafbcb",
    "m5_hare_fast/seed0/checkpoint.pt": "f4041b8c580bea18908e8660c0ac6e6c",
    "m5_hare_fast/seed0/summary.json": "c482d78cbb64e6f28c05daddf89a3bbc",
    "m5_hare_fasthide/seed0/checkpoint.pt": "5d50ce2d41aadb38c10039536537eb50",
    "m5_hare_fasthide/seed0/summary.json": "d1f741df54a73e580432a19ab4eb7046",
    "m6_intent/seed0/checkpoint.pt": "ad6ba39826431a91c5fe97dca463a21a",
    "m6_intent/seed0/summary.json": "817d4d3ebd4df552d6db484079c34dd0",
    "m6_intent_fast/seed0/checkpoint.pt": "a31eefbff69fbf622cf655ecdd1890e2",
    "m6_intent_fast/seed0/summary.json": "387dccd8e7325fff193b28549b2d1e1f",
    "m7_carcass/seed0/checkpoint.pt": "761d6eca8109b1a4481e95ca7482f691",
    "m7_carcass/seed0/summary.json": "41438ea9bf343b9b433eebb68e126a2d",
    "m7_carcass_lean/seed0/checkpoint.pt": "77e2169118a364aaa1b3d14f3ce4e0ba",
    "m7_carcass_lean/seed0/summary.json": "35a17733b1155ec69e18e01edcfbb8f5",
    "m8_identity_carcass/seed0/checkpoint.pt": "66055391fbd63a6dd4c90c56540ec3a2",
    "m8_identity_carcass/seed0/summary.json": "c5906576a1498f7de91ccd5724897ee4",
    "m9_stage_a/seed0/checkpoint.pt": "4de837b11487b9672b2e8c52d6fbb8a1",
    "m9_stage_a/seed0/summary.json": "c7102ceb0a50116422c1810694af0f97",
    "tune_capture_e100/seed0/checkpoint.pt": "d4b3eb45513dd44fd0cacbda04768a7a",
    "tune_capture_e100/seed0/summary.json": "c11e503d107900da24fa0cdb1f30c44d",
}


def arm(name: str, seed: int = 0) -> Path:
    """Return the committed fixture directory for one arm, checking it is there.

    Args:
        name: Arm directory name, e.g. ``m6_intent``.
        seed: Seed subdirectory; every committed arm is seed 0.

    Returns:
        The path to ``tests/fixtures/arms/<name>/seed<seed>``.

    Raises:
        FileNotFoundError: The arm is not committed. Raised rather than returned as a
            missing path, because a resolver handed a nonexistent directory produces a
            config-not-found error twenty frames away, and the message here can name the
            cause: either the arm belongs in :data:`GRID_ARMS` and its test should carry
            the ``arms`` marker, or it was never staged.
    """
    path = ARMS_ROOT / name / f"seed{seed}"
    if not path.is_dir():
        raise FileNotFoundError(
            f"no committed fixture at {path}. Committed arms are "
            f"{[f'{a}/seed{s}' for a, s in COMMITTED_ARMS]}; the arm x seed grids that "
            "are deliberately not committed are "
            f"{[f'{a}/seed{s}' for a, s in GRID_ARMS]} "
            "and their tests carry the 'arms' marker. If this arm is neither, it was "
            "not staged -- check that the path does not contain a directory named "
            "'runs', which .gitignore:20 matches at any depth."
        )
    return path


def grid_arm(name: str, seed: int) -> Path:
    """Return an uncommitted grid directory under the real ``runs/`` tree.

    No existence check: callers are the ``arms``-marked tests, which are gated by
    :func:`grid_is_present` and skip before they get here.
    """
    return RUNS_ROOT / name / f"seed{seed}"


def missing_grid_arms() -> list[str]:
    """Return the :data:`GRID_ARMS` directories that are not on this machine.

    Empty on the machine that trained them, and the whole list on a fresh clone. The
    ``arms`` marker's skip reason is built from this, so the reason names the missing
    directories rather than saying "data absent".
    """
    return [
        f"{name}/seed{seed}"
        for name, seed in GRID_ARMS
        if not (grid_arm(name, seed) / "summary.json").is_file()
    ]


def grid_is_present() -> bool:
    """Whether every :data:`GRID_ARMS` directory is available.

    The predicate behind the ``arms`` skip. It is asserted to be **True** on a machine
    holding the grid by ``test_the_arms_skip_predicate_is_false_when_the_grid_is_here``,
    so the skip cannot quietly become permanent where the data exists.
    """
    return not missing_grid_arms()


def skip_reason() -> str:
    """Return the ``arms`` skip reason, naming what is absent and where it lives."""
    return (
        "needs the full arm x seed grid, which is not committed: missing "
        f"{missing_grid_arms()} under {RUNS_ROOT}/. These 12.4 MB of checkpoints are "
        "deliberately not in version control; the "
        "committed eleven arms in tests/fixtures/arms/ cover the default suite."
    )
