"""The tuning map's measurement instrument: one parameter, every level, per seed.

Reads what the tuning map is written from. Two sources, and the split is
deliberate:

* **Ecosystem columns** come out of each run's own ``summary.json`` -- 30 held-out
  layouts under the trained policy, and the **uniform-random control on the very
  same layouts**, which the trainer already records as
  ``baseline_uniform_random``. ``_evaluate_episodes`` draws its layout seeds from
  ``EVAL_SEED_BAND`` for every phase of every run, so the control is paired with
  the treatment layout for layout rather than merely drawn from the same
  distribution. Nothing has to be re-simulated to get it.
* **Behavioural columns** -- strikes per victim, killers per kill inside one strike
  cycle, trigger discipline off cooldown -- are not in ``summary.json`` and are
  re-measured here with ``scripts/viewer_behaviour_probe.py`` over its 12 held-out
  layouts, against a uniform-random probe on the same 12.

**The statistical rule here is not a milestone's, and it is enforced by what this
script refuses to print.** Three seeds cannot establish a difference between
adjacent levels against the seed variance this project has measured, and two
conclusions have already been retracted here for over-claiming. So there is no
p-value, no z and no significance verdict anywhere below. What is printed instead,
for every adjacent pair of levels:

* every seed's own value, never a mean alone
* whether **all three seeds move the same way** -- the honest strength claim
  available with three seeds
* whether the **gap between the level means exceeds the spread within either
  level**, where spread is the full per-seed range

"agree, and gap > spread" is the strongest phrase this script will emit. Where the
seeds disagree it says so and does not smooth it.

**The pooling convention, stated once.** Ecosystem columns are per-episode means
over 30 layouts per seed, and all three seeds run the identical 30, so the
mean-of-seeds and the pooled mean are the same arithmetic; the mean-of-seeds is
printed. Behavioural columns are ratios whose per-seed sample counts differ --
badly, since a seed that kills 13 prey contributes a third of the victims of one
that kills 38 -- so those are pooled into one numerator and one denominator, with
the per-seed values printed beside them.

The committed default is one level of every parameter and is **not** retrained for
each: it is ``runs/m3d_cost_c000``, which is ``configs/default.yaml`` itself.
``scripts/m3d_cost_sweep.check_reference_arm`` asserts that, and this script calls
it before reading anything.

Run: ``python -m scripts.tuning_report --parameter damage``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scripts.m3c_diagnosis import collect
from scripts.m3d_cost_sweep import PARAMETERS, SEEDS, Parameter, check_reference_arm
from scripts.m3d_cost_report import collect_control
from scripts.viewer_behaviour_probe import (
    WIDE_SPREAD_DEG,
    SlotStats,
    slot_readings,
)
from src.algorithms.mappo import TrainerConfig
from src.envs.observation import PREDATOR, PREY

# The ecosystem readings, in the order the map's plain-language description argues
# them: who died and of what, who was left, and what either side was paid.
ECOSYSTEM = (
    "prey eaten/ep",
    "pred starved/ep",
    "prey starved/ep",
    "starv:pred",
    "pred survivors",
    "prey survivors",
    "mortality/ep",
    "grazes/ep",
    "pred return",
    "prey return",
    "pred survivor E",
    "prey survivor E",
    "episode length",
)
# The behavioural readings the probe is needed for.
BEHAVIOUR = (
    "strikes landed/ep",
    "wounds/ep",
    "strikes per victim",
    "killers/kill (cyc)",
    "attempts/ep",
    "hit rate",
    "discipline",
    "discipline/control",
    # Rates per unit of time rather than per episode, for the one dial that changes
    # what an episode is worth; see :func:`behaviour`.
    "attempts/1k pred-steps",
    "strikes/1k pred-steps",
    "kills/200 steps",
    "grazes/1k prey-steps",
    "killers/kill (raw)",
    "multi-killer victims",
    "share of victims 2+",
    "pred-pred sep m",
    "pred stalled frac",
    "pred speed m/s",
)
# Columns the direction test is run on. Not all of them: a direction verdict on
# fifteen correlated columns is a licence to quote whichever one moved.
HEADLINE = (
    "prey eaten/ep",
    "pred starved/ep",
    "prey starved/ep",
    "pred survivors",
    "prey survivors",
    "pred return",
    "prey return",
)


def _read_summary(run: str) -> dict:
    """Return one run's parsed ``summary.json``."""
    return json.loads((Path(run) / "summary.json").read_text(encoding="utf-8"))


def _shipped_default(block: str, field: str):
    """Return what today's :class:`TrainerConfig` defaults one config field to."""
    return getattr(getattr(TrainerConfig(), block), field)


def ecosystem(block: dict) -> dict[str, float]:
    """Reduce one evaluation phase to the ecosystem readings.

    ``captures`` is prey eaten: a capture is a Prey killed by a Predator, and the
    only other way anything dies here is starvation. So total mortality is the three
    death causes added, out of a 12 agent roster, and ``starv:pred`` is the ratio the
    project's balance target is stated on. Predators cannot be killed, only starved,
    which is why there is no predation column for them.
    """
    eaten = block["captures"]
    starved = block["predator_starvations"] + block["prey_starvations"]
    return {
        "prey eaten/ep": eaten,
        "pred starved/ep": block["predator_starvations"],
        "prey starved/ep": block["prey_starvations"],
        "starv:pred": starved / eaten if eaten else float("inf"),
        "pred survivors": block["predator_survivors"],
        "prey survivors": block["prey_survivors"],
        "mortality/ep": starved + eaten,
        "grazes/ep": block["grazes"],
        "pred return": block["predator_return"],
        "prey return": block["prey_return"],
        "pred survivor E": block["predator_survivor_energy"],
        "prey survivor E": block["prey_survivor_energy"],
        "episode length": block["episode_length"],
    }


def probe_counts(probe) -> dict[str, float]:
    """Return one probe's unreduced counters, so pooling happens once and visibly.

    Counters rather than means, because the three seeds contribute wildly unequal
    samples to every ratio below and a mean of per-seed ratios silently reweights
    them. ``victims`` is the denominator of the two pack columns and is the count of
    Prey that died **of predation**: a starved Prey has no killers and no strikes,
    and averaging over it drags both columns toward zero. That defect has been hit
    before; the probe already excludes starved Prey and this keeps the exclusion
    visible.
    """
    wedge = np.asarray(probe.ready_with_target, dtype=np.float64)
    none = np.asarray(probe.ready_without_target, dtype=np.float64)
    return {
        "episodes": float(probe.episodes),
        # The denominators every rate below is quoted per, and they are counters for
        # the same reason the ratios are: an episode is not a fixed amount of time
        # once ``max_cycles`` is a swept field, so a per-episode figure and a per-step
        # figure disagree by the length ratio and only one of them is comparable
        # across levels. ``decision_steps`` is the episode lengths summed;
        # ``pred_steps`` and ``prey_steps`` are live agent-steps, which is the
        # denominator an attempt rate wants -- a Predator that starved on step 40
        # cannot pull a trigger on step 41 and must not be in it.
        "decision_steps": float(sum(probe.lengths)),
        "pred_steps": float(len(probe.predator_energy)),
        "prey_steps": float(len(probe.prey_energy)),
        "strikes_landed": float(probe.strikes_landed),
        "grazes": float(probe.grazes),
        "kills": float(probe.captures),
        "strikes_on_victims": float(sum(probe.strikes_per_victim)),
        "killers_in_cycle": float(sum(probe.killers_within_cycle)),
        # The integer the pack columns are actually made of: victims that more than one
        # Predator damaged inside one strike cycle. A mean of 1.13 over 30 victims is
        # four such kills, and reading it as a 13% tendency to hunt together is the
        # mistake this counter exists to prevent -- the figure moves by 1/victims per
        # kill, so an arm with few kills has a coarse and jumpy denominator.
        "multi_killer_victims": float(
            sum(1 for count in probe.killers_within_cycle if count >= 2)
        ),
        # The raw count beside the within-cycle one, and it is here to be discounted
        # rather than quoted: it credits a Predator whose damage the victim healed off
        # entirely, and a longer episode gives more room for exactly that scattered
        # lone wounding. Reported so the gap between the two stays visible.
        "killers_raw": float(sum(probe.killers_per_victim)),
        # Milestone 7. The pairs actually PAID: the living subset of ``killers_raw``.
        # ``_apply_damage`` zeroes the rows of contributors that starved before their
        # victim died, so the undivided rule pays this count of whole captures and not
        # the raw one -- which is the difference between the split counterfactual being
        # "exactly ``killers/kill (raw)``" and being a number one pair too large.
        "paid_killers": float(sum(probe.paid_per_victim)),
        # And what the arena paid, read off ``capture_credit``: one per victim under the
        # split rule, one per paid contributor under undivided credit. Reported beside
        # the reconstruction above so the payout table cross-checks itself.
        "credit_paid": float(probe.credit_paid),
        # The floor undivided credit does not have. Shared kills by the paid count, how
        # many of them paid somebody whose last hit was outside the finishing strike
        # cycle, and the distribution of what those secondary contributors held: any
        # nonzero share buys the same whole capture as half the work.
        "shared_paid_victims": float(probe.shared_paid_victims),
        "shared_paid_stale": float(probe.shared_paid_stale),
        "minor_paid_n": float(len(probe.minor_paid_share)),
        "minor_paid_share_sum": float(np.sum(probe.minor_paid_share)),
        # Two buckets rather than a minimum, because these counters are POOLED BY
        # ADDITION over seeds and the sum of three minima is not a minimum. A quarter
        # and a tenth bracket the case the missing floor exists for: a whole capture
        # paid for a scratch.
        "minor_paid_below_quarter": float(
            np.sum(np.asarray(probe.minor_paid_share, dtype=np.float64) < 0.25)
        ),
        "minor_paid_below_tenth": float(
            np.sum(np.asarray(probe.minor_paid_share, dtype=np.float64) < 0.1)
        ),
        "minor_paid_stale": float(np.sum(probe.minor_paid_stale)),
        "victims": float(len(probe.killers_within_cycle)),
        # Predator-Predator separation, and the two idling columns. Sums over
        # (pair, step) and (Predator, step) samples respectively, so pooling them is
        # addition and the mean is denominator-safe across episode lengths.
        "separation_sum": float(np.sum(probe.pairwise_separation)),
        "separation_n": float(len(probe.pairwise_separation)),
        "stalled_sum": float(np.sum(probe.stalled)),
        "stalled_n": float(len(probe.stalled)),
        # The second idling counter, at the threshold the arena's metabolic rest
        # branch actually keys on rather than at the looser one beside it. See
        # ``Probe.rest_branch``: only below ``MOVING_SPEED_EPS`` is resting charged
        # as resting, so this is the counter an argument about the idling loophole
        # has to be made from and ``stalled_*`` is not.
        "rest_branch_sum": float(np.sum(probe.rest_branch)),
        "rest_branch_n": float(len(probe.rest_branch)),
        # Milestone 5's two Prey-side counters, summed over (Prey, step) samples for
        # the same denominator reason. ``frozen`` is the hiding predicate; ``concealed``
        # is the subset of it that the trait actually acts on, i.e. frozen AND beyond
        # the flush distance from the nearest Predator. Both are recorded on arms where
        # hiding is off, where they are the counterfactual and the control for it.
        "prey_frozen_sum": float(np.sum(probe.prey_frozen)),
        "prey_frozen_n": float(len(probe.prey_frozen)),
        "prey_concealed_sum": float(np.sum(probe.prey_concealed)),
        "prey_concealed_n": float(len(probe.prey_concealed)),
        # Milestone 6's encirclement counters. Sums over (Prey, Predator pair, step)
        # samples for the spread and over (Prey, step) samples for the two
        # denominators, so pooling is addition and no mean-of-means is taken. The
        # ``wide`` counter is the numerator of "the fraction of pair-observations
        # exceeding 90 degrees", which is a share of pairs and not of Prey.
        "encircle_spread_sum": float(np.sum(probe.encircle_spread)),
        "encircle_pairs": float(len(probe.encircle_spread)),
        "encircle_wide": float(
            np.sum(np.asarray(probe.encircle_spread) > WIDE_SPREAD_DEG)
        ),
        "encircled_sum": float(np.sum(probe.encircle_opportunity)),
        "encircled_n": float(len(probe.encircle_opportunity)),
        "encircle_pack_sum": float(np.sum(probe.encircle_pack)),
        "encircle_pack_n": float(len(probe.encircle_pack)),
        "encircle_possible_sum": float(np.sum(probe.encircle_possible)),
        "encircle_possible_n": float(len(probe.encircle_possible)),
        "pred_speed_sum": float(np.sum(probe.predator_speed)),
        # And the Prey's, which Milestone 5 cannot be read without: the treatment is a
        # Prey speed ceiling, so "did the faster team actually run faster" is the first
        # question, and a ceiling raised over a speed nobody reaches answers it with no.
        "prey_speed_sum": float(np.sum(probe.prey_speed)),
        "attempts": float(probe.triggers.attempts.sum()),
        "hits": float(probe.triggers.hits.sum()),
        "wedge_fires": float(wedge.sum()),
        "wedge_steps": float(wedge.size),
        "none_fires": float(none.sum()),
        "none_steps": float(none.size),
        "pred_starved": float(probe.starvations[PREDATOR]),
        "prey_starved": float(probe.starvations[PREY]),
    }


def behaviour(counts: dict[str, float], control_discipline: float) -> dict[str, float]:
    """Reduce probe counters to the reported behavioural quantities."""
    episodes = max(counts["episodes"], 1.0)
    victims = counts["victims"]
    fire_wedge = counts["wedge_fires"] / max(counts["wedge_steps"], 1.0)
    fire_none = counts["none_fires"] / max(counts["none_steps"], 1.0)
    discipline = fire_wedge / fire_none if fire_none else float("nan")
    steps = max(counts["decision_steps"], 1.0)
    pred_steps = max(counts["pred_steps"], 1.0)
    prey_steps = max(counts["prey_steps"], 1.0)
    return {
        "strikes landed/ep": counts["strikes_landed"] / episodes,
        # Landed strikes that did not kill. Identically zero before damage existed,
        # because one hit was one kill.
        "wounds/ep": (counts["strikes_landed"] - counts["kills"]) / episodes,
        # Landed strikes it actually took to kill each Prey that died. The aggregate
        # strikes/kills ratio cannot answer this: its numerator also counts wounds on
        # Prey which never died.
        "strikes per victim": (
            counts["strikes_on_victims"] / victims if victims else float("nan")
        ),
        "killers/kill (cyc)": (
            counts["killers_in_cycle"] / victims if victims else float("nan")
        ),
        "attempts/ep": counts["attempts"] / episodes,
        "hit rate": counts["hits"] / max(counts["attempts"], 1.0),
        "discipline": discipline,
        "discipline/control": (
            discipline / control_discipline if control_discipline else float("nan")
        ),
        # The same events per unit of time rather than per episode, because an
        # episode is not a fixed amount of time when ``max_cycles`` moves. Rates that
        # belong to a Predator's decision are quoted per 1,000 live Predator-steps;
        # team events are quoted per 200 decision steps, which is one default-length
        # episode, so the column can be read against the per-episode row above it.
        "attempts/1k pred-steps": 1000.0 * counts["attempts"] / pred_steps,
        "strikes/1k pred-steps": 1000.0 * counts["strikes_landed"] / pred_steps,
        "kills/200 steps": 200.0 * counts["kills"] / steps,
        "grazes/1k prey-steps": 1000.0 * counts["grazes"] / prey_steps,
        # Read the within-cycle column, not this one. Both are reported because the
        # gap between them is the size of the inflation a longer episode buys.
        "killers/kill (raw)": (
            counts["killers_raw"] / victims if victims else float("nan")
        ),
        # Milestone 7. The uplift the payout table is quoted from, and it is the paid
        # count rather than the raw one: undivided credit pays one whole capture per
        # LIVING contributor, and a contributor that starved before its victim died is
        # in ``killers/kill (raw)`` and in nobody's income.
        "killers/kill (paid)": (
            counts["paid_killers"] / victims if victims else float("nan")
        ),
        "paid pairs": counts["paid_killers"],
        "credit paid": counts["credit_paid"],
        # The discontinuity at zero damage share, reported and not changed. See
        # ``Probe.minor_paid_share``: these are the paid contributors other than the
        # largest on each shared kill, and "stale" means the last hit landed outside one
        # strike cycle of the kill -- a whole capture for a bite taken long before.
        "shared kills (paid)": counts["shared_paid_victims"],
        "shared kills, a stale payee": counts["shared_paid_stale"],
        "minor payees": counts["minor_paid_n"],
        "minor payee share": (
            counts["minor_paid_share_sum"] / counts["minor_paid_n"]
            if counts["minor_paid_n"]
            else float("nan")
        ),
        "minor payees <0.25": counts["minor_paid_below_quarter"],
        "minor payees <0.10": counts["minor_paid_below_tenth"],
        "minor payees stale": counts["minor_paid_stale"],
        # The same evidence as a count and a share, because the mean above is a coarse
        # reading of a small integer: one extra co-attacker moves it by 1/victims.
        "multi-killer victims": counts["multi_killer_victims"],
        "share of victims 2+": (
            counts["multi_killer_victims"] / victims if victims else float("nan")
        ),
        "pred-pred sep m": (
            counts["separation_sum"] / counts["separation_n"]
            if counts["separation_n"]
            else float("nan")
        ),
        "pred stalled frac": (
            counts["stalled_sum"] / counts["stalled_n"]
            if counts["stalled_n"]
            else float("nan")
        ),
        # Occupancy of the arena's own resting branch, reported beside the column
        # above and not instead of it: the two answer different questions and the
        # 5x gap between the thresholds is most of the first column's value.
        "pred rest-branch frac": (
            counts["rest_branch_sum"] / counts["rest_branch_n"]
            if counts["rest_branch_n"]
            else float("nan")
        ),
        "pred speed m/s": counts["pred_speed_sum"] / pred_steps,
        "prey speed m/s": counts["prey_speed_sum"] / prey_steps,
        # Hiding, from the Prey side. The first is how often a Prey holds still, the
        # second how often holding still is buying it anything -- and the gap between
        # them is what stops "prey froze more" from being read as "hiding worked".
        "prey frozen frac": (
            counts["prey_frozen_sum"] / counts["prey_frozen_n"]
            if counts["prey_frozen_n"]
            else float("nan")
        ),
        "prey concealed frac": (
            counts["prey_concealed_sum"] / counts["prey_concealed_n"]
            if counts["prey_concealed_n"]
            else float("nan")
        ),
        # Milestone 6. Encirclement, which is the only coordination column here that
        # does not need a hit to have landed: the mean angular separation of Predator
        # pairs sharing one Prey, and the share of those pairs on opposite sides of it.
        # ``nan`` rather than zero when no pair ever occurred -- an arm whose Predators
        # never share a Prey has no spread, and zero would read as "shoulder to
        # shoulder", which is the opposite reading.
        "encircle spread deg": (
            counts["encircle_spread_sum"] / counts["encircle_pairs"]
            if counts["encircle_pairs"]
            else float("nan")
        ),
        "share of pairs >90 deg": (
            counts["encircle_wide"] / counts["encircle_pairs"]
            if counts["encircle_pairs"]
            else float("nan")
        ),
        # The two denominators, kept beside the means rather than behind them: how often
        # a Prey has two Predators on it at all, and how many it has when it does.
        "encircled prey frac": (
            counts["encircled_sum"] / counts["encircled_n"]
            if counts["encircled_n"]
            else float("nan")
        ),
        "preds per encircled prey": (
            counts["encircle_pack_sum"] / counts["encircle_pack_n"]
            if counts["encircle_pack_n"]
            else float("nan")
        ),
        # The conditioning fraction of the column above. ~3.3 of 4 Predators starve per
        # episode at the default, so a denominator of every live Prey-step would report
        # Predator mortality as an absence of encirclement.
        "2+ preds alive frac": (
            counts["encircle_possible_sum"] / counts["encircle_possible_n"]
            if counts["encircle_possible_n"]
            else float("nan")
        ),
        "encircle pairs": counts["encircle_pairs"],
        "victims": victims,
        "n wedge": counts["wedge_steps"],
    }


def add(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    """Return the element-wise sum of two counter dicts."""
    return {key: left[key] + right[key] for key in left}


def read_level(
    parameter: Parameter, values: tuple[float, ...], with_probe: bool
) -> dict:
    """Measure one level: ecosystem per seed from disk, behaviour from the probe."""
    runs = [f"{parameter.run_dir(values)}/seed{seed}" for seed in SEEDS]
    summaries = [_read_summary(run) for run in runs]
    # The run directory names the level; this checks the run's own saved config
    # agrees. A table built from a mislabelled directory is the failure mode that
    # costs a whole night, and it is one line to rule out.
    for run, summary in zip(runs, summaries):
        block = summary["config"]
        for index, (field_block, field) in enumerate(parameter.fields_moved):
            recorded = block.get(field_block, {})
            if field not in recorded:
                # A run that predates the block entirely, which is only readable as the
                # shipped default -- so the level had better BE the default. Milestone
                # 5's reference arm is exactly this case: it is ``configs/default.yaml``
                # trained before ``traits`` existed, it is forbidden from being
                # retrained, and the absence of the block is a complete description of
                # the arena it ran in. A non-default level with nothing recorded is
                # still an error, which is what keeps this from being a hole.
                assert values[index] == _shipped_default(field_block, field), (
                    f"{run} records nothing for {field_block}.{field}, which can only "
                    f"be read as the shipped default "
                    f"{_shipped_default(field_block, field)!r} -- but this level is "
                    f"{values[index]!r}, so the run cannot be the arm it is filed as"
                )
                continue
            assert recorded[field] == values[index], (
                f"{run} was trained with {field_block}.{field}={recorded[field]}, not "
                f"{values[index]} -- the level and the run directory disagree"
            )
    level = {
        "values": values,
        "runs": runs,
        "trained": [ecosystem(summary["final_eval"]) for summary in summaries],
        "control": [
            ecosystem(summary["baseline_uniform_random"]) for summary in summaries
        ],
        "layouts": [len(summary["eval_layout_seeds"]) for summary in summaries],
    }
    if not with_probe:
        return level
    probes = [collect(run, True) for run in runs]
    counts = [probe_counts(probe) for probe in probes]
    control_probe = collect_control(runs[0])
    control = probe_counts(control_probe)
    pooled_counts = counts[0]
    for entry in counts[1:]:
        pooled_counts = add(pooled_counts, entry)
    control_read = behaviour(control, 1.0)
    # Milestone 8.3's per-slot block, carried beside the pooled columns rather than
    # folded into them: it is a dict of arrays per statistic and it does not reduce to
    # one number, which is the whole point -- a team mean cannot show a division of
    # labour. The probes themselves are kept alive for this rather than reduced inline,
    # which costs a few megabytes and is why ``collect`` is no longer called inside
    # ``probe_counts``'s argument list.
    level["slots"] = [slot_readings(probe.slots) for probe in probes]
    level["slots pooled"] = slot_readings(
        SlotStats.merged([probe.slots for probe in probes])
    )
    level["slots control"] = slot_readings(control_probe.slots)
    # The control divided by itself is exactly 1.0, and printing that rather than
    # ``discipline / 1.0`` is the point: ``discipline/control`` is a ratio to a
    # quantity whose expectation is 1.0 by construction, so the control's own cell in
    # that column carries no information and must not look as though it does.
    control_read["discipline/control"] = 1.0
    level["behaviour"] = [
        behaviour(entry, control_read["discipline"]) for entry in counts
    ]
    level["behaviour pooled"] = behaviour(pooled_counts, control_read["discipline"])
    level["behaviour control"] = control_read
    return level


def direction(left: list[float], right: list[float]) -> str:
    """Describe how a metric moves between two adjacent levels, without a p-value.

    The seeds are **paired**: seed *i* at one level and seed *i* at the next share a
    training seed, so their difference is a within-seed difference and the sign of it
    is meaningful in a way that a difference of two independent means is not. Three
    of those signs agreeing is the strongest honest claim available here, and the
    spread comparison is the second: if the gap between the level means is smaller
    than the range the seeds cover inside either level, the levels are not separated
    by anything this design can see.
    """
    deltas = [b - a for a, b in zip(left, right)]
    gap = abs(float(np.mean(right)) - float(np.mean(left)))
    spread = max(float(np.ptp(left)), float(np.ptp(right)))
    # Three-way, not two. A seed that did not move at all is not a seed that moved
    # the other way, and labelling (+0.87, +0.00, +0.60) a disagreement would be a
    # false alarm on a column where nothing contradicts anything. Only a genuine sign
    # conflict earns the loud label.
    if all(value > 0.0 for value in deltas):
        agreement = "all up"
    elif all(value < 0.0 for value in deltas):
        agreement = "all down"
    elif all(value >= 0.0 for value in deltas):
        agreement = "up, one flat"
    elif all(value <= 0.0 for value in deltas):
        agreement = "down, one flat"
    else:
        agreement = "SEEDS DISAGREE"
    clears = "gap>spread" if gap > spread else "gap<=spread"
    # The three paired differences themselves. The spread test is deliberately
    # conservative and can read "gap<=spread" while every seed moved substantially,
    # because the spread it compares against is the *within-level* range at whichever
    # end is noisier -- and at the committed default that range is large. Printing
    # the deltas is what lets a reader see the difference between "all three moved a
    # lot, from scattered starting points" and "all three barely moved".
    shifts = "  ".join(f"{value:+.3f}" for value in deltas)
    return (
        f"{agreement:14s} {clears:11s} gap {gap:8.3f} spread {spread:8.3f}"
        f"   per-seed shift {shifts}"
    )


def _table(title: str, keys: tuple[str, ...], levels: list[dict], source: str) -> None:
    """Print one metric x level table of mean-of-seeds values.

    A ``nan`` in a survivor-energy cell is a reading rather than a defect: the
    trainer averages that column over survivors, so a seed whose whole team died in
    every episode has no survivor to average and contributes ``nan``, which then
    propagates. Substituting zero would report a team that was wiped out as one that
    survived on an empty stomach, so it is left visible and flagged below the table.
    """
    print(f"\n=== {title} ===")
    header = "".join(f"{level['tag']:>14s}" for level in levels)
    print(f"{'metric':22s}{header}{'    (random control, mean of seeds)':>0s}")
    for key in keys:
        cells = ""
        for level in levels:
            values = [reading[key] for reading in level[source]]
            cells += f"{float(np.mean(values)):14.3f}"
        controls = "  ".join(
            f"{float(np.mean([r[key] for r in level['control']])):.2f}"
            for level in levels
        )
        suffix = f"    ctrl {controls}" if source == "trained" else ""
        print(f"{key:22s}{cells}{suffix}")
    empty = [
        level["tag"]
        for level in levels
        if any(
            not np.isfinite(reading.get("pred survivor E", 0.0))
            or not np.isfinite(reading.get("prey survivor E", 0.0))
            for reading in level[source]
        )
    ]
    if empty:
        print(
            f"  nan survivor energy at {', '.join(empty)}: at least one seed ended "
            "every episode with no survivor on that team, so there is nothing to "
            "average. Not zero -- absent."
        )


def _per_seed(keys: tuple[str, ...], levels: list[dict], source: str) -> None:
    """Print every seed's own value, which no mean above is allowed to replace."""
    print("\n=== per seed, because a mean of three is not a measurement ===")
    for key in keys:
        print(f"  {key}")
        for level in levels:
            values = [reading[key] for reading in level[source]]
            readings = "  ".join(f"{value:9.3f}" for value in values)
            print(
                f"    {level['tag']:>10s}  {readings}   mean "
                f"{float(np.mean(values)):9.3f}  range {float(np.ptp(values)):7.3f}"
            )


def _directions(levels: list[dict]) -> None:
    """Print the adjacent-level direction verdicts for the headline columns.

    ``levels`` is the dial's **axis**, with any control levels already removed by
    :func:`main`. A control that shares an episode length with a treatment arm and
    differs only in whether the metabolic clock was rescaled is not the next point
    along anything, and a "t600 -> naive400" verdict would be arithmetic nonsense
    printed in the same format as a real one.
    """
    print("\n=== between adjacent levels: do the seeds agree, and is the gap real ===")
    print("  No significance test. 'all up'/'all down' means all three paired seeds")
    print("  moved the same way; 'gap>spread' means the level means are further apart")
    print("  than the seeds range inside either level. Both together is the strongest")
    print("  claim this design supports.")
    for left, right in zip(levels, levels[1:]):
        print(f"  {left['tag']} -> {right['tag']}")
        for key in HEADLINE:
            verdict = direction(
                [reading[key] for reading in left["trained"]],
                [reading[key] for reading in right["trained"]],
            )
            print(f"    {key:22s}{verdict}")


def _extremes(levels: list[dict], default_index: int) -> None:
    """Print the low-versus-high and default-versus-each-end comparisons.

    Adjacent levels are the wrong comparison for a three-seed design and the tables
    above show why: neighbouring levels of a dial are close enough that the seed
    noise swamps the step. The **ends** are a different question, and it is the one
    the map was asked -- too far left against too far right -- so the same direction
    test is run across the whole range and from the default to each end. A dial can
    easily be unseparable step by step and unanimous end to end, and reporting only
    the steps would hide a monotone response.
    """
    print()
    print("=== across the range, and from the default to each end ===")
    print("  Same test as above, wider baseline. This is the comparison a three-seed")
    print("  design can actually make.")
    pairs = [("low -> high", levels[0], levels[-1])]
    if default_index > 0:
        pairs.append(("default -> low", levels[default_index], levels[0]))
    if default_index < len(levels) - 1:
        pairs.append(("default -> high", levels[default_index], levels[-1]))
    for label, left, right in pairs:
        print(f"  {label}  ({left['tag']} -> {right['tag']})")
        for key in HEADLINE:
            verdict = direction(
                [reading[key] for reading in left["trained"]],
                [reading[key] for reading in right["trained"]],
            )
            print(f"    {key:22s}{verdict}")


def _behaviour_detail(levels: list[dict]) -> None:
    """Print the behavioural columns pooled, per seed, and against the control.

    **Every column gets its control, not just ``discipline``.** The control is the
    *chance floor* for the two pack columns, and a ``killers/kill`` of 1.07 means
    nothing until the figure a uniform-random Predator team reaches on the same
    layouts sits beside it: co-attack inside one strike cycle happens by coincidence
    at some rate, and that rate is measurable rather than assumable.

    **And every column gets its seeds**, which is this module's own stated rule and
    was previously honoured for ``discipline`` alone -- while ``killers/kill``, which
    two hypotheses rest on, got a pooled number and nothing else. The pooled row is
    one numerator over one denominator, so it is *not* the mean of the three per-seed
    values and cannot be checked against them unless they are printed.

    ``discipline/control`` is the one column whose control cell is 1.000 by
    construction rather than by measurement. The control draws actions
    state-independently (``viewer_behaviour_probe.py``,
    ``rng.uniform(-1.0, 1.0, size=4)``), so ``P(fire|wedge) == P(fire|none)`` and that
    ratio has an expectation of *exactly* 1.0 -- dividing by a single 5-draw estimate
    of a known constant adds the estimate's noise and removes no bias. Rank levels on
    the raw ``discipline`` row above it, not on the ratio.
    """
    print("\n=== behaviour, pooled over 3 seeds x 12 held-out layouts ===")
    header = "".join(f"{level['tag']:>14s}" for level in levels)
    print(f"{'metric':22s}{header}    (random control, same 12 layouts x 5 draws)")
    for key in BEHAVIOUR + ("victims", "n wedge"):
        cells = "".join(f"{level['behaviour pooled'][key]:14.3f}" for level in levels)
        controls = "  ".join(
            f"{level['behaviour control'][key]:.3f}" for level in levels
        )
        print(f"{key:22s}{cells}    ctrl {controls}")
    print()
    print("  per seed, because the pooled row above is not their mean:")
    for key in BEHAVIOUR + ("victims",):
        print(f"  {key}")
        for level in levels:
            readings = "  ".join(
                f"{reading[key]:9.3f}" for reading in level["behaviour"]
            )
            print(
                f"    {level['tag']:>10s}  {readings}   pooled "
                f"{level['behaviour pooled'][key]:9.3f}   ctrl "
                f"{level['behaviour control'][key]:9.3f}"
            )
    print()
    print("  discipline off cooldown, per seed, before the control divide:")
    for level in levels:
        values = "  ".join(
            f"{reading['discipline']:.3f}" for reading in level["behaviour"]
        )
        control = level["behaviour control"]
        print(
            f"    {level['tag']:>10s}  {values}   pooled "
            f"{level['behaviour pooled']['discipline']:.3f}   random control "
            f"{control['discipline']:.3f} over {control['n wedge']:.0f} control "
            f"wedge-steps   n wedge {level['behaviour pooled']['n wedge']:.0f}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command line parser for the report."""
    parser = argparse.ArgumentParser(description="Report one tuning-map parameter.")
    parser.add_argument("--parameter", required=True, choices=sorted(PARAMETERS))
    parser.add_argument(
        "--no-probe",
        action="store_true",
        help="Skip the 12-layout behavioural probe and report only what is on disk.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print every level of one parameter, per seed, with the direction verdicts."""
    arguments = build_arg_parser().parse_args(argv)
    parameter = PARAMETERS[arguments.parameter]
    check_reference_arm()
    levels = []
    for values in parameter.levels:
        level = read_level(parameter, values, not arguments.no_probe)
        level["tag"] = parameter.tag(values)
        level["on axis"] = parameter.on_axis(values)
        levels.append(level)
    # The direction tests run along the dial's axis only. Off-axis levels are
    # controls, they still appear in every table above, and they are named here so a
    # reader can see which comparisons were not made.
    axis = [level for level in levels if level["on axis"]]
    off_axis = [level["tag"] for level in levels if not level["on axis"]]
    axis_default = axis.index(levels[parameter.default_index])

    moved = ", ".join(f"{block}.{field}" for block, field in parameter.fields_moved)
    print(f"parameter: {parameter.key} -- {parameter.summary}")
    print(f"fields moved: {moved}   levels: {[level['tag'] for level in levels]}")
    print(f"default level: {parameter.tag(parameter.levels[parameter.default_index])}")
    for level in levels:
        print(f"  {level['tag']:>10s}  {level['runs'][0].rsplit('/', 1)[0]}")
    print(
        "pooling: ecosystem columns are per-episode means over "
        f"{levels[0]['layouts'][0]} held-out layouts per seed, identical layouts "
        "across seeds, so mean-of-seeds and pooled are the same arithmetic. "
        "Behavioural ratios are pooled into one numerator and one denominator "
        "because the seeds contribute unequal samples."
    )
    if off_axis:
        print(
            f"off-axis levels, excluded from the direction tests below: {off_axis}. "
            "They are controls rather than points on this dial, so an adjacent-level "
            "verdict against them would be meaningless."
        )
    _table("the ecosystem, mean of 3 seeds", ECOSYSTEM, levels, "trained")
    _per_seed(HEADLINE, levels, "trained")
    _directions(axis)
    _extremes(axis, axis_default)
    if not arguments.no_probe:
        _behaviour_detail(levels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
