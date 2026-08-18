"""Measure whether a pregnant Prey is eaten at a higher rate than a non-pregnant one.

Milestone 9 shipped with this column disclosed as missing. It tests a design claim --
``pregnant_speed_scale`` is a fitness tradeoff, and a tradeoff only exists if being
slower is being caught -- and it was the one documented trait whose outcome column was
still an intention rather than a measurement.

Run: ``python -m scripts.m9_pregnancy_predation``

What is measured, and why in these units. **Predation deaths per 1,000 female-Prey live
agent-steps, pregnant against not pregnant.** Female Prey because only females gestate,
so males and Predators are not in either denominator. Per live agent-step because a
pregnant female exists for a small and variable fraction of an episode -- a per-episode
death count would report the arm where more females happened to conceive as the deadlier
one. Pregnancy is read at the START of the step in which the death notice arrives,
because that is the state she was in while the strike was resolved.

**The event counts are printed beside every ratio, and that is the point of this script
rather than a courtesy.** The first run of it put every per-seed pregnant numerator at 0
to 2 death events. A ratio built on two deaths against one is not a finding, it is a
coin, and a reader who sees only the ratio cannot know which. So the counts are in the
table, the pooled row is printed under it, and this script deliberately returns 0
whichever way the ratio falls: **nothing here is a pass/fail gate.**

**Two conditions, one estimator, and the second one is why the question is answerable
at all.** Becoming pregnant requires ``mating_energy``, so a pregnant female is by
construction a female who recently reached high energy -- she has been grazing, which
means she has been spending time at food. Pregnant and non-pregnant females are
therefore not two random halves of one population, and the ratio between them conflates
**the speed penalty** with **selection on who conceives and where**. More episodes
measure that confounded quantity more precisely and never separate it. So every arm is
replayed a second time with ``pregnant_speed_scale = 1.0`` and nothing else changed:
pregnancy still happens, gestation still costs energy, the same policies act on the same
layouts, only the penalty is gone. The contrast between the two conditions is the test
of the design claim; the ratio inside one condition is not.

**Known limitation, stated here rather than buried.** The 1.0 condition evaluates each
policy **off the distribution it trained on** -- the same caveat ``build_env``'s
docstring raises about replaying a policy in an arena it never saw. That is why it is a
control and not a second measurement of the shipped world.

This is a **fresh replay, not a re-reading of ``final_eval``**. It plays held-out layout
seeds from :data:`EVAL_SEED_BAND` and samples actions the way
``MAPPOTrainer._run_episode`` does, but the torch generator's state at that point cannot
be reconstructed, so the episodes are statistically comparable to the summary table and
not bit-identical to it. Both earlier replays of this quantity had the same property.

The raw integer tallies are written to :data:`TALLY_PATH`, which is under ``results/``
and therefore committed: ``runs/`` is gitignored and nothing beneath it has ever been in
history, so a measurement preserved there is one ``git clean`` from gone and cannot be
checked without re-running it. Every figure printed below is re-derivable from those
four counts per arm per condition by arithmetic alone.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from scripts.viewer_behaviour_probe import build_env
from src.envs.observation import PREY, SEX_FEMALE, ReproductionConfig
from src.visualization.run_loader import load_team_policies, resolve_reproduction_config

ARMS = ("m9_stage_a", "m9_stage_b")
SEEDS = (0, 1, 2)
# The band ``TrainingConfig.eval_episodes`` used on these arms, and the same one
# ``src.algorithms.mappo.EVAL_SEED_BAND`` names. Extending the count within it cannot
# collide with a training layout, which is
# ``test_the_pregnancy_band_is_held_out_from_every_training_band`` rather than a claim.
EVAL_SEED_BAND = 900_000
# The module default, unchanged: it is what ``measure`` uses when no count is passed and
# it is the count the instrument's own test replays.
EPISODES = 30
# The pre-registered count, from base rates of 0.05 pregnant and 0.889 non-pregnant
# deaths per arm-episode: ~50 and ~890 events per arm-condition, a standard error of
# 0.145 on the log ratio and an interval of about x/÷1.33. **N is fixed and must not be
# raised after the result is seen.** If the interval straddles 1 the honest deliverable
# is "not settled at N = 1,000" plus the N that would settle an effect of the size
# observed -- never more episodes until the answer changes.
MEASUREMENT_EPISODES = 1_000
# Fixed so a re-run of this script reproduces itself, which is the most it can promise.
TORCH_SEED = 9
# The control's one variable. 1.0 is the top of ``ReproductionConfig``'s own permitted
# range for this field, so the arena accepts it without any bound being relaxed.
CONTROL_SPEED_SCALE = 1.0
# ``None`` is "whatever this arm trained under", resolved from its own summary.json,
# which is the measurement. The float is the control.
CONDITIONS: tuple[tuple[str, float | None], ...] = (
    ("measured", None),
    ("control", CONTROL_SPEED_SCALE),
)
TALLY_PATH = Path("results/m9_pregnancy_tallies.json")
COUNT_KEYS = ("pregnant_deaths", "pregnant_steps", "other_deaths", "other_steps")


def condition_reproduction(
    run: str, pregnant_speed_scale: float | None = None
) -> ReproductionConfig:
    """Return the reproduction block one condition replays ``run`` under.

    ``None`` resolves the arm's own block and changes nothing. A float returns
    ``dataclasses.replace`` of that resolved block -- **never a hand-built
    ``ReproductionConfig``**, because a hand-built one silently drops whatever the
    resolver would have supplied, which is the Milestone 7 failure shape exactly.

    **What the assertions below do and do not fence.** On the float branch they are
    real: they fail if the override differs in any field but ``pregnant_speed_scale``,
    and they fail if it differs in **no** field, which is an arm already carrying the
    control's value and having no control at all. **On the ``None`` branch they are a
    tautology, kept for symmetry.** ``override`` *is* ``resolved`` there -- the same
    object -- so ``differing`` compares it with itself and is unconditionally ``[]``,
    ``expected`` is ``[]``, and no input can make either assertion fail. Moving the
    check here put it within reach of the float branch; it did not give the ``None``
    branch teeth.

    **The load-bearing fence is elsewhere, and it is named here so nobody trusts the
    wrong thing.** The failure it guards is :data:`CONDITIONS` collapsing to two
    entries that both resolve the arm, making the control a second copy of the
    measurement while 405 tests stay green -- ``carcass=None`` from M7 verbatim.
    What stops it is the **shape guard at the top of** :func:`main` -- exactly two
    entries, exactly one ``None``, exactly one float -- together with
    ``test_the_two_pregnancy_conditions_are_not_the_same_condition``, which drives both
    the collapsed form and a non-float override. Those were verified to fail on
    sabotage. This function's ``None`` branch was not, because it cannot.
    """
    resolved = resolve_reproduction_config(run)
    override = (
        resolved
        if pregnant_speed_scale is None
        else replace(resolved, pregnant_speed_scale=pregnant_speed_scale)
    )
    differing = [
        entry.name
        for entry in fields(ReproductionConfig)
        if getattr(override, entry.name) != getattr(resolved, entry.name)
    ]
    expected = [] if pregnant_speed_scale is None else ["pregnant_speed_scale"]
    assert differing == expected, (
        f"condition {pregnant_speed_scale!r} on {run} had to change {expected} and "
        f"changed {differing}: an empty list where a field was asked for means the arm "
        "already carries this value and the 'control' is a second copy of the "
        "measurement"
    )
    assert override.pregnant_speed_scale == (
        resolved.pregnant_speed_scale
        if pregnant_speed_scale is None
        else pregnant_speed_scale
    ), f"{run}: the condition's speed penalty is not the one that was asked for"
    return override


def build_condition_env(run: str, pregnant_speed_scale: float | None = None):
    """Return the arm's own arena, with the pregnancy penalty overridden or not.

    Both conditions come through this one function and this one call to
    :func:`~scripts.viewer_behaviour_probe.build_env`, so every block -- metabolism,
    traits, carcass, identity, reproduction -- is resolved from the run's own
    ``summary.json`` in both. **Nothing on disk is touched:** ``configs/default.yaml``
    and the two M9 configs are not involved in a replay, and the override lives in
    memory for the life of this process.

    The block is written onto the constructed env rather than passed to the constructor,
    and the two assertions are what make that equivalent rather than merely convenient.
    ``ApexMatrixEnv.__init__`` reads exactly two fields out of this block --
    ``extra_predator_slots`` and ``extra_prey_slots``, which size the roster -- and both
    are asserted to be the ones the env was already built from. Everything else is read
    live: ``_pregnancy_authority`` reads ``self.reproduction`` on every step, and
    ``reset`` hands ``self.reproduction`` to ``WorldState``, so the arena and the
    observation both see the override from the first step of the first episode.
    """
    env = build_env(run)
    block = condition_reproduction(run, pregnant_speed_scale)
    assert env.roster_predators == env.num_predators + block.extra_predator_slots, (
        f"{run}: the override would resize the Predator roster from "
        f"{env.roster_predators} to {env.num_predators + block.extra_predator_slots}, "
        "which the constructor has already fixed"
    )
    assert env.roster_prey == env.num_prey + block.extra_prey_slots, (
        f"{run}: the override would resize the Prey roster from {env.roster_prey} to "
        f"{env.num_prey + block.extra_prey_slots}, which the constructor has already "
        "fixed"
    )
    env.reproduction = block
    return env


def replay(env, policies, episodes: int) -> dict[str, int]:
    """Play ``episodes`` held-out layouts and tally female-Prey deaths and steps.

    Returns four integers: predation deaths and live agent-steps, each split by whether
    the female was pregnant at the start of the step. Counts rather than rates, so the
    division happens once at the end over the right denominator.

    Split out of :func:`measure` so the read order can be tested against an arena that
    changes a pregnancy flag inside its own ``step`` -- see
    ``test_the_pregnancy_flag_is_read_before_the_step_and_not_after``. Reading after the
    step is wrong for two reasons at once and both are silent: a female who conceives
    during the step she is taken would be recorded as having been caught while carrying,
    and a female who gives birth during a step would be recorded as not carrying through
    it.
    """
    tally = {key: 0 for key in COUNT_KEYS}
    for index in range(episodes):
        torch.manual_seed(TORCH_SEED + index)
        observations, _ = env.reset(seed=EVAL_SEED_BAND + index)
        world = env.world
        while env.agents:
            live = set(env.agents)
            actions: dict[str, np.ndarray] = {}
            for team, policy in policies.items():
                subset = {
                    key: value
                    for key, value in observations.items()
                    if key in live and key.startswith(team)
                }
                # ``deterministic=False``, matching the evaluation the summary table
                # reports: ``MAPPOTrainer._run_episode`` calls ``act`` at its default.
                actions.update(
                    policy.act_from_observations(subset, deterministic=False)
                )

            # Read BEFORE the step. She was carrying while the strike was resolved, and
            # a birth or a death inside the step would rewrite the flag underneath us.
            rows = world.team_rows(PREY)
            females = rows[world.sex[rows] == SEX_FEMALE]
            carrying = {
                int(row): bool(world.pregnant[row])
                for row in females
                if world.agent_ids[row] in live
            }
            tally["pregnant_steps"] += sum(carrying.values())
            tally["other_steps"] += len(carrying) - sum(carrying.values())

            observations, _, _, _, infos = env.step(actions)
            for row, pregnant in carrying.items():
                info = infos.get(world.agent_ids[row])
                if info is None or not info["captured"]:
                    continue
                tally["pregnant_deaths" if pregnant else "other_deaths"] += 1
    return tally


def measure(
    run: str,
    episodes: int | None = None,
    pregnant_speed_scale: float | None = None,
) -> dict[str, int]:
    """Replay one run under one condition and return its four integer counts.

    ``episodes`` defaults to the module's :data:`EPISODES` rather than to a literal, so
    a caller that rebinds the constant gets what it asked for. ``pregnant_speed_scale``
    is the condition: ``None`` is the arm as trained, a float is the control.
    """
    env = build_condition_env(run, pregnant_speed_scale)
    policies = load_team_policies(run, device=torch.device("cpu"))
    try:
        return replay(env, policies, EPISODES if episodes is None else episodes)
    finally:
        env.close()


def rate(deaths: int, steps: int) -> float:
    """Deaths per 1,000 live agent-steps; nan on an empty denominator."""
    return 1000.0 * deaths / steps if steps else float("nan")


def ratio(tally: dict[str, int]) -> float:
    """Pregnant rate over non-pregnant rate; nan wherever it is undefined.

    Three separate ways it is undefined and all three return nan rather than 0.0 or a
    ``ZeroDivisionError``: no pregnant female was ever alive, no non-pregnant female was
    ever alive, or no non-pregnant female was ever eaten. "The rate is zero" and "there
    is no rate" are different readings and a table that prints 0.00 for both is lying
    about one of them.
    """
    carrying = rate(tally["pregnant_deaths"], tally["pregnant_steps"])
    other = rate(tally["other_deaths"], tally["other_steps"])
    if math.isnan(carrying) or math.isnan(other) or other == 0.0:
        return float("nan")
    return carrying / other


def log_ratio_interval(tally: dict[str, int], z: float = 1.96) -> tuple[float, float]:
    """95% interval on the rate ratio by the **Katz log method**.

    Two independent Poisson death counts over fixed exposures. The delta-method
    standard error of ``log(ratio)`` is ``sqrt(1/pregnant_deaths + 1/other_deaths)`` --
    the exposures drop out because they are not random -- so the interval is
    ``ratio * exp(-+ z * se)`` and it is multiplicative rather than symmetric. This is
    the method N was pre-registered from: at 50 and 890 deaths ``se`` is 0.145 and the
    interval is about x/÷1.33.

    It is a **precision statement about one arm's measurement**, which is what has to
    sit beside every ratio. It is *not* an inference across the three seeds, which
    three seeds cannot support; no p-value is computed over the six arms anywhere in
    this script.

    ``(nan, nan)`` when either death count is zero. ``log(0)`` has no interval and
    substituting a half-event correction would put an invented number in the table.
    """
    centre = ratio(tally)
    carrying, other = tally["pregnant_deaths"], tally["other_deaths"]
    if math.isnan(centre) or carrying <= 0 or other <= 0:
        return (float("nan"), float("nan"))
    spread = math.exp(z * math.sqrt(1.0 / carrying + 1.0 / other))
    return (centre / spread, centre * spread)


def settling_episodes(tally: dict[str, int], episodes: int, z: float = 1.96) -> float:
    """Episodes per arm-condition at which this effect's interval would clear 1.

    The number reported *instead of* raising N after seeing the direction: it is
    reported, not acted on. The Katz interval clears 1 when ``|log(ratio)| > z * se``,
    and ``se`` falls as ``1/sqrt(N)`` because both death counts scale with exposure, so
    the required N is the observed one times ``(z * se / |log ratio|) ** 2``.

    ``nan`` when the ratio is undefined or exactly 1, where no finite N settles it.
    """
    centre = ratio(tally)
    carrying, other = tally["pregnant_deaths"], tally["other_deaths"]
    if math.isnan(centre) or carrying <= 0 or other <= 0 or centre == 1.0:
        return float("nan")
    standard_error = math.sqrt(1.0 / carrying + 1.0 / other)
    return episodes * (z * standard_error / abs(math.log(centre))) ** 2


def contrast_settling_episodes(
    measured: dict[str, int], control: dict[str, int], episodes: int, z: float = 1.96
) -> float:
    """Episodes per arm-condition at which the CONTRAST's interval would clear 1.

    The settling figure for the quantity the design claim turns on, and it is emitted
    from committed code rather than derived by hand, on the principle that a figure no
    committed code prints is a figure nobody re-runs and nothing fences.

    Same scaling as :func:`settling_episodes`: all four death counts grow with exposure,
    so ``se(log ratio of ratios)`` falls as ``1/sqrt(N)`` and the required N is the
    observed one times ``(z * se / |log contrast|) ** 2``. **This is reported, never
    acted on.** N was fixed before the result was seen, and raising N afterwards is
    the same act as tuning a coefficient until a curve rises; if this N is ever spent it
    must be pre-registered in advance of the run.

    ``nan`` where the contrast is undefined or exactly 1.
    """
    centre, _, _ = contrast(measured, control)
    deaths = (
        measured["pregnant_deaths"],
        measured["other_deaths"],
        control["pregnant_deaths"],
        control["other_deaths"],
    )
    if math.isnan(centre) or centre == 1.0 or min(deaths) <= 0:
        return float("nan")
    standard_error = math.sqrt(sum(1.0 / count for count in deaths))
    return episodes * (z * standard_error / abs(math.log(centre))) ** 2


def _row(label: str, tally: dict[str, int]) -> str:
    """Format one arm-condition as a table row: every count beside its rate."""
    low, high = log_ratio_interval(tally)
    return (
        f"{label:25s} "
        f"{rate(tally['pregnant_deaths'], tally['pregnant_steps']):8.2f} "
        f"{tally['pregnant_deaths']:7d} {tally['pregnant_steps']:11d} "
        f"{rate(tally['other_deaths'], tally['other_steps']):9.2f} "
        f"{tally['other_deaths']:8d} {tally['other_steps']:12d} "
        f"{ratio(tally):7.2f} {low:7.2f} {high:7.2f}"
    )


def _header() -> str:
    """The column names of the per-arm table, and the widths every row is built to."""
    return (
        f"{'condition / arm':25s} {'preg/1k':>8s} {'preg n':>7s} {'preg steps':>11s} "
        f"{'other/1k':>9s} {'other n':>8s} {'other steps':>12s} {'ratio':>7s} "
        f"{'lo95':>7s} {'hi95':>7s}"
    )


def _pooled(tallies: list[dict[str, int]]) -> dict[str, int]:
    """Sum tallies key by key. Pooling is by **addition of counts**, never a mean of
    per-arm rates: three arms whose females died at different times carry different
    exposures, and a mean of ratios reweights them by nothing in particular.
    """
    return {key: sum(tally[key] for tally in tallies) for key in COUNT_KEYS}


def contrast(measured: dict[str, int], control: dict[str, int]) -> tuple[float, ...]:
    """Return ``(ratio of ratios, lo95, hi95)`` for one condition against the other.

    **The quantity the design claim actually turns on, and it was missing from the
    first report.** "The ratio is 1.30 at 0.7 and 1.10 at 1.0" is two
    measurements; whether they differ is a third, and reporting the first two and then
    naming a cause is exactly backwards -- the error Milestone 9 already shipped once.

    Four independent Poisson counts, so the delta-method standard error of the log of
    the ratio of ratios is the sum in quadrature of all four reciprocals::

        se = sqrt(1/preg_m + 1/other_m + 1/preg_c + 1/other_c)

    and the interval is multiplicative about the centre, as the Katz interval is.
    ``nan`` wherever any of the four death counts is zero: this ratio needs its events
    printed beside it exactly as the others do, so the counts travel with it.
    """
    left, right = ratio(measured), ratio(control)
    deaths = (
        measured["pregnant_deaths"],
        measured["other_deaths"],
        control["pregnant_deaths"],
        control["other_deaths"],
    )
    if math.isnan(left) or math.isnan(right) or right == 0.0 or min(deaths) <= 0:
        return (float("nan"), float("nan"), float("nan"))
    centre = left / right
    spread = math.exp(1.96 * math.sqrt(sum(1.0 / count for count in deaths)))
    return (centre, centre / spread, centre * spread)


def _stages() -> list[tuple[str, list[str]]]:
    """The pooling groupings: each stage alone, then all six arms.

    Stage A alone does not clear 1 and a reader is entitled to see that beside the
    six-arm headline rather than to have to derive it from the tallies.
    """
    groups: list[tuple[str, list[str]]] = [
        (arm, [f"runs/{arm}/seed{seed}" for seed in SEEDS]) for arm in ARMS
    ]
    return groups + [("all six arms", _runs())]


def _write_tallies(
    path: Path, episodes: int, results: dict, blocks: dict, layout: dict
) -> None:
    """Write the raw integer tallies where they can be checked by hand.

    Under ``results/`` and therefore committed. ``runs/`` is gitignored and no file
    beneath it has ever been in history, so a 54-minute measurement written there could
    not be checked without re-running it. Every printed figure follows from these four
    counts per arm per condition by arithmetic alone; the resolved reproduction block is
    recorded beside them so the one-variable claim is checkable without a replay.

    ``layout`` carries, per arm-condition, the torch thread count in force and the wall
    clock either side of it. **The thread count is recorded because it is the one
    process-level setting that could make the twelve conditions arithmetically
    incomparable**, and this project has measured exactly that shape: a 1-ulp
    difference in a beam direction amplified into categorical disagreement on ~49%
    of comparisons, and under ``deterministic=False`` a 1-ulp logit shift can flip a
    drawn action. Nothing in ``src/`` or ``scripts/`` calls ``torch.set_num_threads``,
    so the count is whatever torch chose at process start -- which is why the uniformity
    below is asserted rather than described. The timestamps are recorded instead of a
    "was anything else running" flag because a flag is a claim and two timestamps are
    checkable against any other job's log.
    """
    threads = {key: entry["torch_num_threads"] for key, entry in layout.items()}
    assert len(set(threads.values())) == 1, (
        "the twelve arm-conditions must all be measured at one torch thread count or "
        "the cross-condition contrast is not arithmetically comparable: got "
        f"{sorted(set(threads.values()))}"
    )

    def arm_entry(name: str, run: str) -> dict:
        """One arm's four counts, with the block it was replayed under beside them."""
        block = blocks[(name, run)]
        return {
            "run": run,
            "pregnant_speed_scale": block.pregnant_speed_scale,
            "reproduction": asdict(block),
            **{key: results[(name, run)][key] for key in COUNT_KEYS},
            **layout[(name, run)],
        }

    payload = {
        "produced_by": "python -m scripts.m9_pregnancy_predation",
        "measures": (
            "predation deaths per 1,000 female-Prey live agent-steps, pregnancy read "
            "at the start of the step"
        ),
        "replay": "fresh replay, not final_eval",
        "episodes_per_arm_condition": episodes,
        "eval_seed_band": EVAL_SEED_BAND,
        "layout_seeds": [EVAL_SEED_BAND, EVAL_SEED_BAND + episodes - 1],
        "torch_seed": TORCH_SEED,
        "torch_seed_per_episode": f"{TORCH_SEED} + episode index",
        # One process measures all twelve conditions in sequence, so the thread count is
        # uniform by construction and not by discipline: torch fixes it at process start
        # and this script never changes it.
        "all_conditions_in_one_process": True,
        "torch_num_threads": sorted(set(threads.values()))[0],
        "conditions": [
            {
                "name": name,
                "pregnant_speed_scale_override": override,
                "arms": [arm_entry(name, run) for run in _runs()],
            }
            for name, override in CONDITIONS
        ],
    }
    path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def _runs() -> list[str]:
    """The six arms, in the order every table and the tallies file report them."""
    return [f"runs/{arm}/seed{seed}" for arm in ARMS for seed in SEEDS]


def _stamp(seconds: float) -> str:
    """Format a wall clock reading as a UTC timestamp to the second."""
    return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _load_tallies(path: Path) -> tuple[dict, dict, dict, int]:
    """Rebuild ``(results, blocks, layout, episodes)`` from a committed tallies file.

    **This exists because of a defect it closed, not as a convenience.** The contrast
    row's two count fields ran together at the delivered magnitudes --
    ``233/1994610/4675``, which cannot be taken apart -- and it went unnoticed *inside
    the table that created it*, because nobody had seen the script's own output at the
    delivered counts since those counts changed. A report
    whose only witness is a 54-minute replay is a report nobody checks.

    This reprints the identical report from the committed JSON in about a second. It
    performs **no replay**: the counts are read, not measured, so it can neither confirm
    nor disturb the measurement -- and ``--tallies`` is refused alongside it so a
    re-print can never overwrite the artifact it was read from.

    The reproduction blocks are re-resolved from each run's own ``summary.json`` and
    asserted equal to what the file recorded, so a tallies file whose blocks disagree
    with disk is refused instead of reprinted.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    episodes = payload["episodes_per_arm_condition"]
    results: dict[tuple[str, str], dict[str, int]] = {}
    blocks: dict[tuple[str, str], ReproductionConfig] = {}
    layout: dict[tuple[str, str], dict] = {}
    recorded = {condition["name"] for condition in payload["conditions"]}
    expected = {name for name, _ in CONDITIONS}
    assert recorded == expected, (
        f"{path} records conditions {sorted(recorded)} and this build measures "
        f"{sorted(expected)}: a file from a different design cannot be reprinted"
    )
    for condition in payload["conditions"]:
        name = condition["name"]
        override = condition["pregnant_speed_scale_override"]
        for arm in condition["arms"]:
            key = (name, arm["run"])
            results[key] = {entry: arm[entry] for entry in COUNT_KEYS}
            block = condition_reproduction(arm["run"], override)
            assert asdict(block) == arm["reproduction"], (
                f"{path} records a reproduction block for {name} {arm['run']} that "
                "disagrees with the run's own summary.json; the file describes an "
                "arena this checkout cannot rebuild"
            )
            blocks[key] = block
            layout[key] = {
                entry: arm[entry]
                for entry in (
                    "torch_num_threads",
                    "started_utc",
                    "finished_utc",
                    "seconds",
                )
                if entry in arm
            }
    missing = [key for key in results if len(layout[key]) != 4]
    assert not missing, f"{path} is missing runtime provenance for {missing}"
    return results, blocks, layout, episodes


def main(argv: list[str] | None = None) -> int:
    """Print both conditions with their event counts, write the tallies, return 0.

    Returns 0 whichever way the ratio falls. This is an instrument, not a gate.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--episodes",
        type=int,
        default=MEASUREMENT_EPISODES,
        help="held-out layouts per arm per condition (R1 pre-registered 1000)",
    )
    parser.add_argument(
        "--tallies",
        type=Path,
        default=TALLY_PATH,
        help="where the raw integer counts are written",
    )
    parser.add_argument(
        "--from-tallies",
        type=Path,
        default=None,
        help=(
            "reprint the whole report from a committed tallies file instead of "
            "replaying: no measurement, about a second, and the tallies file is not "
            "rewritten"
        ),
    )
    args = parser.parse_args(argv)
    # A reprint must never be able to overwrite the artifact it is reading. Both flags
    # together is the one combination that could silently turn a one-second check into
    # a rewrite of the 54-minute measurement, so it is refused rather than resolved.
    assert not (
        args.from_tallies is not None
        and any(flag == "--tallies" for flag in (argv or []))
    ), "--from-tallies reprints an existing file and cannot be combined with --tallies"

    # The one shape that makes this run vacuous while exiting 0: two conditions that
    # are the same condition. Asserted here as well as tested, because the failure is
    # silent everywhere else -- the table prints, the counts are real, and the contrast
    # is a number divided by itself.
    #
    # ONE guard, not two. The two it replaces both said "exactly one" in their
    # messages, so no test could tell which had fired, and the cases only
    # the first caught -- a length other than 2, or three conditions carrying one float
    # -- were driven by nothing. Folding them removes the ambiguity rather than papering
    # over it, and the message names all three quantities so a failure says which.
    overrides = [override for _, override in CONDITIONS]
    shape = (
        len(CONDITIONS),
        overrides.count(None),
        [isinstance(override, float) for override in overrides].count(True),
    )
    assert shape == (2, 1, 1), (
        "CONDITIONS must be TWO entries: one measured (None, the arm as "
        "trained) and one control (a float override). It is "
        f"{len(CONDITIONS)} entries with {shape[1]} resolving the arm and {shape[2]} "
        f"overriding the penalty: {CONDITIONS}"
    )

    print(__doc__.splitlines()[0])
    print()
    print(
        f"{args.episodes} held-out layouts per arm per condition, seeds "
        f"{EVAL_SEED_BAND}-{EVAL_SEED_BAND + args.episodes - 1}. "
        "FRESH REPLAY, NOT final_eval: the torch generator state at evaluation cannot "
        "be reconstructed."
    )
    print(
        "Condition 'measured' replays each arm under its own resolved "
        "pregnant_speed_scale; 'control' overrides that one field to "
        f"{CONTROL_SPEED_SCALE} in memory and changes nothing else. The control "
        "evaluates each policy OFF the distribution it trained on -- that is what "
        "makes it a control and not a second measurement of the shipped world."
    )
    print()
    header = _header()
    print(header)
    print("-" * len(header))

    results: dict[tuple[str, str], dict[str, int]] = {}
    blocks: dict[tuple[str, str], ReproductionConfig] = {}
    layout: dict[tuple[str, str], dict] = {}
    replayed = args.from_tallies is None
    if not replayed:
        results, blocks, layout, args.episodes = _load_tallies(args.from_tallies)
    for name, override in CONDITIONS:
        for run in _runs():
            if replayed:
                blocks[(name, run)] = condition_reproduction(run, override)
                started = time.time()
                results[(name, run)] = measure(
                    run, episodes=args.episodes, pregnant_speed_scale=override
                )
                # Read inside the loop rather than once at the top, so a thread count
                # that changed between conditions would be recorded and then refused by
                # ``_write_tallies`` instead of being averaged over silently.
                layout[(name, run)] = {
                    "torch_num_threads": torch.get_num_threads(),
                    "started_utc": _stamp(started),
                    "finished_utc": _stamp(time.time()),
                    "seconds": round(time.time() - started, 1),
                }
            print(_row(f"{name} {run[5:]}", results[(name, run)]), flush=True)
            if replayed:
                print(f"  done {name} {run}", file=sys.stderr, flush=True)
        pool = _pooled([results[(name, run)] for run in _runs()])
        print(_row(f"{name} POOLED", pool))
        print("-" * len(header))

    print()
    for name, override in CONDITIONS:
        tallies = [results[(name, run)] for run in _runs()]
        above = sum(ratio(tally) > 1.0 for tally in tallies)
        pool = _pooled(tallies)
        low, high = log_ratio_interval(pool)
        print(
            f"{name}: pregnant/not ratio above 1 on {above} of {len(tallies)} arms; "
            f"pooled ratio {ratio(pool):.2f} [{low:.2f}, {high:.2f}] on "
            f"{pool['pregnant_deaths']} pregnant deaths over "
            f"{pool['pregnant_steps']} steps against {pool['other_deaths']} over "
            f"{pool['other_steps']}."
        )
        print(
            f"{name}: an effect of this size clears 1 at "
            f"{settling_episodes(pool, args.episodes):.0f} episodes per arm-condition "
            "(reported, not acted on -- R1 fixed N in advance)."
        )
    print()

    # The pooling convention, and the grouping that does NOT clear 1 printed beside
    # the one that does. The six-arm row is the headline; Stage A alone is not.
    # Every ratio in this block carries the events under it -- BOTH conditions'
    # pregnant and non-pregnant counts -- because the contrast's standard error is built
    # from all four and a table that shows two of them is showing half the denominator.
    print(
        "pooled by ADDITION OF COUNTS, per stage and over all six arms. Both "
        "conditions and the contrast, with the events under every interval:"
    )
    # Widths are explicit and sized for the DELIVERED counts, not for a test fixture's.
    # The first version used ``{...:<3d}`` and ``{...:<5d}`` with ``.ljust``/``.rjust``
    # applied to concatenated literals -- no-ops on an f-string already built -- so at
    # four-digit counts the two fields ran together as
    # ``233/1994610/4675``, which a reader cannot take apart: it parses equally as
    # ``233/1994, 610/4675``. It passed its own fence because the fence's hand-built
    # counts were two digits where the real ones are four.
    stage_header = (
        f"{'grouping':14s} {'cond':>9s} {'ratio':>7s} {'lo95':>7s} {'hi95':>7s} "
        f"{'preg n 0.7/1.0':>15s} {'other n 0.7/1.0':>17s} {'clears 1':>9s}"
    )
    print(stage_header)
    print("-" * len(stage_header))
    for label, runs in _stages():
        pools = {
            name: _pooled([results[(name, run)] for run in runs])
            for name, _ in CONDITIONS
        }
        for name, _ in CONDITIONS:
            pool = pools[name]
            low, high = log_ratio_interval(pool)
            print(
                f"{label:14s} {name:>9s} {ratio(pool):7.3f} {low:7.3f} {high:7.3f} "
                f"{pool['pregnant_deaths']:15d} {pool['other_deaths']:17d} "
                f"{'yes' if low > 1.0 else 'NO':>9s}"
            )
        centre, low, high = contrast(pools["measured"], pools["control"])
        pregnant_pair = (
            f"{pools['measured']['pregnant_deaths']}"
            f"/{pools['control']['pregnant_deaths']}"
        )
        other_pair = (
            f"{pools['measured']['other_deaths']}/{pools['control']['other_deaths']}"
        )
        print(
            f"{label:14s} {'contrast':>9s} {centre:7.3f} {low:7.3f} {high:7.3f} "
            f"{pregnant_pair:>15s} {other_pair:>17s} "
            f"{'yes' if low > 1.0 else 'NO':>9s}"
        )
        print("-" * len(stage_header))
    print()

    print("paired per-seed contrast, which is the actual test of the design claim:")
    banner = (
        f"{'arm':16s} {'ratio@0.7':>10s} {'preg n':>7s} {'other n':>8s} "
        f"{'ratio@1.0':>10s} {'preg n':>7s} {'other n':>8s} {'0.7 / 1.0':>10s} "
        f"{'lo95':>7s} {'hi95':>7s} {'clears 1':>9s}"
    )
    print(banner)
    print("-" * len(banner))
    for run in _runs():
        left_tally = results[("measured", run)]
        right_tally = results[("control", run)]
        centre, low, high = contrast(left_tally, right_tally)
        print(
            f"{run[5:]:16s} {ratio(left_tally):10.2f} "
            f"{left_tally['pregnant_deaths']:7d} {left_tally['other_deaths']:8d} "
            f"{ratio(right_tally):10.2f} "
            f"{right_tally['pregnant_deaths']:7d} {right_tally['other_deaths']:8d} "
            f"{centre:10.2f} {low:7.2f} "
            f"{high:7.2f} {'yes' if low > 1.0 else 'NO':>9s}"
        )
    pooled_measured = _pooled([results[("measured", run)] for run in _runs()])
    pooled_control = _pooled([results[("control", run)] for run in _runs()])
    centre, low, high = contrast(pooled_measured, pooled_control)
    print()
    print(
        "RATIO OF RATIOS, pooled, which is whether the two conditions differ at all: "
        f"{centre:.3f} [{low:.3f}, {high:.3f}] on "
        f"{pooled_measured['pregnant_deaths']}/{pooled_measured['other_deaths']} "
        f"deaths at 0.7 against {pooled_control['pregnant_deaths']}/"
        f"{pooled_control['other_deaths']} at 1.0."
    )
    print(
        "IT DOES NOT EXCLUDE 1 unless the interval above says so. Two ratios and a "
        "difference are three quantities: whether pregnant females die more is settled "
        "by the table above; WHETHER THE SPEED PENALTY IS THE CAUSE is settled by this "
        "line and by nothing else in this output."
    )
    needed = contrast_settling_episodes(pooled_measured, pooled_control, args.episodes)
    print(
        f"a contrast of this size clears 1 at {needed:.0f}"
        " episodes per arm-condition (REPORTED, NOT ACTED ON -- N was fixed before the "
        "result was seen, and raising it afterwards is tuning a coefficient until a "
        "curve rises)."
    )
    print()

    if replayed:
        _write_tallies(args.tallies, args.episodes, results, blocks, layout)
        print(
            f"raw integer tallies written to {args.tallies}; the default "
            f"{TALLY_PATH} is under results/ and therefore committed, because runs/ is "
            "gitignored and nothing beneath it has ever been in history."
        )
    else:
        print(
            f"REPRINTED from {args.from_tallies} -- no episodes were replayed and no "
            "tallies file was written. Every figure above is the committed counts put "
            "through the committed printer, which is what makes the report checkable "
            "without spending the measurement again."
        )
    print(
        "Rules that bind this table: counts beside every ratio, per-seed rows always, "
        "rates per live agent-step and never per-episode totals, pooling by addition "
        "of counts, and no significance test across the three seeds -- direction "
        "agreement plus spread is the claim. Exit 0 whichever way the ratio falls."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
