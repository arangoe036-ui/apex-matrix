"""Guards for the tuning-map sweep machinery in ``scripts/m3d_cost_sweep.py``.

The map's levels are declared in a registry and trained unattended overnight, which
makes two mistakes expensive in a way they were not before: a level the arena refuses
would abort a sweep hours after it was declared, and a "default" level that is not
actually the committed default would silently turn the reuse of the already-trained
reference arm into a comparison of two different configurations. Both are checked here
at CPU speed.

Nothing in this file reads ``runs/``, which is gitignored: these must pass on a clean
clone with no trained arms in it.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from scripts.m3d_cost_sweep import (
    BASE_CONFIG,
    CONFIG_BLOCKS,
    PARAMETERS,
    REFERENCE_ARM,
    Parameter,
    sweep_parameter,
    write_override,
)
from scripts.tuning_report import direction
from src.algorithms.mappo import TrainerConfig
from tests import fixtures


def test_every_map_level_generates_a_config_the_arena_accepts(tmp_path: Path) -> None:
    """No declared level may be one ``MetabolismConfig`` refuses.

    The failure this prevents: a sweep aborting at 4 a.m. on level three of four
    because a rate the registry declares trips a degeneracy guard. Loading the
    generated file runs ``__post_init__``, which is the guard, so this is the same
    check the trainer would do -- eight hours earlier and for free.
    """
    for parameter in PARAMETERS.values():
        for values in parameter.levels:
            path = tmp_path / f"{parameter.key}_{parameter.tag(values)}.yaml"
            made = TrainerConfig.load(
                write_override(parameter.fields_moved, values, path)
            )
            for index, (block, field) in enumerate(parameter.fields_moved):
                assert getattr(getattr(made, block), field) == values[index]


def test_the_sweep_writer_moves_only_the_fields_it_names(tmp_path: Path) -> None:
    """Every other field in every block stays at the committed default's value.

    This is the property that makes "one parameter at a time" a checked fact rather
    than a claim, and it is asserted field by field here rather than by the equality
    ``write_override`` already runs internally -- so a future edit that loosens that
    assertion still fails a test.

    The blocks come from :data:`CONFIG_BLOCKS`, which is derived from
    ``TrainerConfig``'s own fields, rather than from a list of them. The list said
    ``("env", "ppo", "training", "metabolism")`` and had therefore silently stopped
    covering ``traits`` when Milestone 5 added it and would have stopped covering
    ``carcass`` now -- a swept field landing in an unlisted block is exactly what this
    test exists to catch.
    """
    base = TrainerConfig.load(BASE_CONFIG)
    for parameter in PARAMETERS.values():
        for values in parameter.levels:
            path = tmp_path / f"only_{parameter.key}_{parameter.tag(values)}.yaml"
            made = TrainerConfig.load(
                write_override(parameter.fields_moved, values, path)
            )
            for block in CONFIG_BLOCKS:
                for entry in fields(type(getattr(base, block))):
                    if (block, entry.name) in parameter.fields_moved:
                        continue
                    where = f"{parameter.key} {parameter.tag(values)}"
                    assert getattr(getattr(made, block), entry.name) == getattr(
                        getattr(base, block), entry.name
                    ), f"{where} moved {block}.{entry.name}"


def test_a_mistyped_swept_field_is_an_error_not_a_new_key(tmp_path: Path) -> None:
    """A field-name typo fails at write time, not three hours later in a table."""
    with pytest.raises(ValueError, match="unknown"):
        write_override(
            (("metabolism", "strike_damge"),), (34.0,), tmp_path / "typo.yaml"
        )


def test_a_swept_field_in_the_wrong_block_is_an_error(tmp_path: Path) -> None:
    """The right field name under the wrong section is refused just as firmly."""
    with pytest.raises(ValueError, match="unknown"):
        write_override(
            (("env", "strike_damage"),), (34.0,), tmp_path / "wrong_block.yaml"
        )


def test_the_default_level_of_every_parameter_is_the_committed_default() -> None:
    """The level marked default must hold ``configs/default.yaml``'s own values.

    This is what licenses reusing the already-trained reference arm as one level of
    every parameter instead of retraining it. Get it wrong and the map's middle
    column is a different configuration from its neighbours, with nothing in the
    output to show it -- the most expensive silent error available in this design.
    Editing a shipped default without moving the registry level fails here.

    Checked against the **loaded** config rather than the raw YAML, because Milestone
    5's ``traits`` block is deliberately absent from ``configs/default.yaml`` and the
    absence is that arm's configuration: one shared speed ceiling and no hiding is what
    every run in ``runs/`` was trained under. Reading the loader is the stronger check
    anyway -- it catches a shipped value the loader would coerce, which reading the file
    does not -- and the absence is asserted separately below, so a ``traits:`` block
    appearing in the committed default still fails here.
    """
    raw = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    shipped = TrainerConfig.load(BASE_CONFIG)
    assert "traits" not in raw, (
        "configs/default.yaml has grown a traits block. The committed default is the "
        "arena every reported figure was measured in, and Milestone 5's reference arm "
        "is that file trained before traits existed -- so the block must stay absent "
        "and the hare arms must carry it in their own generated configs"
    )
    for parameter in PARAMETERS.values():
        values = parameter.levels[parameter.default_index]
        for index, (block, field) in enumerate(parameter.fields_moved):
            recorded = getattr(getattr(shipped, block), field)
            assert recorded == values[index], (
                f"{parameter.key}'s default level says {field}={values[index]} but "
                f"configs/default.yaml loads as {recorded}"
            )
        assert parameter.is_default(values)
        # Milestone 6 is the one parameter whose default level is trained rather than
        # read from the reference arm, because its treatment is the observation width
        # and the reference arm's weights are the wrong width to load at all. The
        # assertion above still binds it: its default level IS the committed default
        # arena, which is what makes "the only difference is the observation" true.
        if parameter.reuse_default:
            assert parameter.run_dir(values) == REFERENCE_ARM
        else:
            assert parameter.run_dir(values) != REFERENCE_ARM
            assert parameter.tag(values) in parameter.run_dir(values)


def test_a_non_default_level_gets_its_own_directory() -> None:
    """A swept level must never resolve to the reference arm's directory."""
    for parameter in PARAMETERS.values():
        for index, values in enumerate(parameter.levels):
            if index == parameter.default_index and parameter.reuse_default:
                continue
            assert parameter.run_dir(values) != REFERENCE_ARM
            assert parameter.tag(values) in parameter.run_dir(values)


def test_every_parameter_declares_one_abbreviation_per_swept_field() -> None:
    """Level tags name every field that moves, so two dials cannot share a tag."""
    for parameter in PARAMETERS.values():
        assert len(parameter.abbreviations) == len(parameter.fields_moved)
        for values in parameter.levels:
            assert len(values) == len(parameter.fields_moved)
        tags = {parameter.tag(values) for values in parameter.levels}
        assert len(tags) == len(
            parameter.levels
        ), f"{parameter.key} has a tag collision"


def test_direction_never_calls_a_flat_seed_a_disagreement() -> None:
    """A seed that did not move is not a seed that moved the other way.

    The loud ``SEEDS DISAGREE`` label is the one a reader acts on, so it has to mean a
    genuine sign conflict. A first version of this reported (+0.87, +0.00, +0.60) as a
    disagreement, which is a false alarm on a column where nothing contradicts
    anything.
    """
    assert "up, one flat" in direction([1.0, 2.0, 3.0], [2.0, 2.0, 4.0])
    assert "down, one flat" in direction([2.0, 2.0, 4.0], [1.0, 2.0, 3.0])
    assert "SEEDS DISAGREE" in direction([1.0, 2.0, 3.0], [2.0, 1.0, 4.0])
    assert "all up" in direction([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    assert "all down" in direction([2.0, 3.0, 4.0], [1.0, 2.0, 3.0])


def test_direction_compares_the_gap_to_the_within_level_spread() -> None:
    """The spread test uses the noisier level's full per-seed range, not a mean.

    ``gap>spread`` is half of the strongest claim the map is allowed to make, so what
    it compares matters. Left spans 2.0 and right spans 0.0 while the means differ by
    10.0, so the gap clears; shifting everything by a constant of 1.0 makes it fail.
    """
    assert "gap>spread" in direction([1.0, 2.0, 3.0], [12.0, 12.0, 12.0])
    assert "gap<=spread" in direction([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])


def test_direction_prints_every_paired_seed_shift() -> None:
    """Per-seed shifts are printed, because the spread test alone is conservative.

    It compares against the within-level range at whichever end is noisier, and at the
    committed default that range is large -- so a column can read ``gap<=spread``
    while all three seeds moved substantially. The shifts are what let a reader tell
    those two situations apart, and dropping them would hide the distinction.
    """
    line = direction([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
    for shift in ("+1.000", "+2.000", "+3.000"):
        assert shift in line


def test_a_parameter_may_be_marked_already_measured() -> None:
    """``retrain=False`` exists so a cited sweep cannot be re-trained by accident.

    The swing price's nine arms already exist under Milestone 3d's naming; the map
    reads them. Without the flag, ``--parameter price`` would train three new levels
    into directories that already hold results.
    """
    assert PARAMETERS["price"].retrain is False
    assert all(
        parameter.retrain for key, parameter in PARAMETERS.items() if key != "price"
    )
    assert PARAMETERS["price"].run_dir((0.9,)) == "runs/m3d_cost_c090"


def test_a_parameter_pairing_two_fields_moves_both(tmp_path: Path) -> None:
    """The food dial is a pair, and both halves must land in their own blocks.

    ``num_food`` is an ``env`` field and ``food_respawn_steps`` a ``metabolism`` one,
    so this is the case where a writer that assumed a single block would fail
    silently by writing one of the two.
    """
    parameter = PARAMETERS["food"]
    assert parameter.fields_moved == (
        ("env", "num_food"),
        ("metabolism", "food_respawn_steps"),
    )
    made = TrainerConfig.load(
        write_override(parameter.fields_moved, (6, 40), tmp_path / "food.yaml")
    )
    assert made.env.num_food == 6
    assert made.metabolism.food_respawn_steps == 40


def test_a_hand_built_parameter_can_override_its_run_directory() -> None:
    """The template and explicit tags are what let an existing sweep be cited."""
    parameter = Parameter(
        key="demo",
        fields_moved=(("metabolism", "strike_damage"),),
        abbreviations=("d",),
        levels=((65.0,), (34.0,)),
        default_index=0,
        summary="demo",
        run_template="runs/legacy_{tag}",
        tags=("keep", "moved"),
    )
    assert parameter.run_dir((65.0,)) == REFERENCE_ARM
    assert parameter.run_dir((34.0,)) == "runs/legacy_moved"


def test_every_parameter_trains_into_the_directory_it_reports_from() -> None:
    """``run_template`` and ``experiment_template`` must compose to the same path.

    The trainer writes to ``runs_root / experiment / seed{n}`` and every report reads
    ``run_dir``. Give a parameter its own run template without matching the experiment
    name and the sweep trains twelve arms into directories the report does not look in
    -- which costs a night and leaves no error message anywhere, because both halves
    work perfectly on their own.
    """
    root = TrainerConfig.load(BASE_CONFIG).training.runs_root
    for parameter in PARAMETERS.values():
        for index, values in enumerate(parameter.levels):
            # A reused default is not trained at all, so it has no experiment name to
            # agree with. Every level that IS trained is checked, which now includes
            # Milestone 6's default-arena arm.
            if index == parameter.default_index and parameter.reuse_default:
                continue
            assert (
                parameter.run_dir(values) == f"{root}/{parameter.experiment(values)}"
            ), f"{parameter.key} {parameter.tag(values)} trains and reports elsewhere"


def test_only_a_control_level_sits_off_the_dial_axis() -> None:
    """``off_chain`` is opt-in, and every level on it is a control with a reason.

    ``naive400`` shares an episode length with ``t400`` and differs only in whether the
    metabolic clock was rescaled, so it is a control on the arithmetic rather than the
    next point along the axis. Milestone 5's ``hide`` is the same shape: it differs from
    ``fasthide`` in the *speed* fields, so an adjacent-level verdict between them would
    read a change in one trait as a change in the other. Milestone 7's ``carcass_lean``
    is the third: it pays undivided capture credit like ``carcass`` and feeds
    contributors like ``split``, so it differs from its neighbour in the *energy* field
    and an adjacent-level verdict between them would read the energy change as the
    reward change. Milestone 8's ``identity_carcass`` is the fourth and the same shape
    again: both identity levels carry the channel, so the two differ from each other in
    the *carcass* fields and an adjacent-level verdict between them would read a change
    in the reward rule as a change in identity. The direction tests skip all four; every
    other level of every other dial stays on its axis, and a dial that quietly excluded
    a level it did not like would fail here.
    """
    controls = {
        "time": ("naive400",),
        "hare": ("hide",),
        "carcass": ("carcass_lean",),
        "identity": ("identity_carcass",),
    }
    time = PARAMETERS["time"]
    assert time.on_axis((400, 3.250, 2)) is True
    assert time.on_axis((400, 8.000, 2)) is False
    hare = PARAMETERS["hare"]
    assert hare.on_axis((8.0, 10.0, True)) is True
    assert hare.on_axis((12.0, 12.0, True)) is False
    carcass = PARAMETERS["carcass"]
    assert carcass.on_axis((True, 1.0)) is True
    assert carcass.on_axis((True, 0.0)) is False
    for key, parameter in PARAMETERS.items():
        assert parameter.off_chain == controls.get(key, ())
        assert all(
            parameter.on_axis(values)
            for values in parameter.levels
            if parameter.tag(values) not in controls.get(key, ())
        )


@pytest.mark.arms
@pytest.mark.skipif(not fixtures.grid_is_present(), reason=fixtures.skip_reason())
def test_a_sweep_restricted_to_an_unknown_tag_is_an_error_not_an_empty_run() -> None:
    """A typo in ``--tags`` must fail loudly, because it looks like success.

    Milestone 4 trains its trap control first and each arm is committed as it lands, so
    the selector is load-bearing. A misspelled tag that quietly trains nothing is
    indistinguishable from a sweep that finished until a report is missing a column
    hours later.
    """
    with pytest.raises(AssertionError, match="no level tagged"):
        sweep_parameter(PARAMETERS["time"], [0], 1, ["t500"])
