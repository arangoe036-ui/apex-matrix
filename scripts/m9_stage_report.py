"""Read the Milestone 9 staging arms out of ``runs/`` and check what must be true.

Every figure this milestone reports is regenerated here rather than quoted, and the two
cross-arm invariants are **asserted rather than printed** -- in Milestone 7 that same
guard printed where it should have raised, and that would have published a fake success
on the one arm the milestone existed to change.

Run: ``python -m scripts.m9_stage_report``

What is checked, and why each one is the check that matters:

* **The two arms are one variable apart in the recorded config.** Not in the YAML, which
  ``test_the_two_stage_configs_differ_in_exactly_one_field`` covers, but in the
  ``summary.json`` each run actually wrote -- so a config that was edited between the
  two launches fails here rather than in a table.
* **Each arm's uniform-random control is bit-identical to the other's on every
  BEHAVIOURAL column.** A uniform-random policy cannot read a reward rule, and
  ``offspring_credit`` touches only the reward: not the energy, not the geometry, not
  the roster. So births, matings, attempts, failed births, survivors, starvations,
  captures, grazes, episode length and both live agent-step counts must agree to the
  last bit. This is the Milestone 7 and Milestone 8 cross-check in its Milestone 9 form.
* **And the RETURN columns must differ, by exactly the credited births.** That is the
  other half and it is the stronger half: the control's return has to move by
  ``OFFSPRING_REWARD * 2 * births / n_team`` and by nothing else, which simultaneously
  says the rule fired, that it is paid to **both** parents, and that it changed nothing
  outside the payout. A control that reproduced the other arm's return exactly
  would mean the treatment never reached the arena.

Rates are per **live agent-step** wherever a per-episode total would now mislead, which
with a population that changes inside an episode is nearly everywhere: a per-episode
total varies with how many agents existed to contribute to it. For a long time only
``birth/1k`` actually was: every other column was a per-episode mean compared
across arms whose episode length (200 against 183) and live agent-steps differ,
including ``grazes``, which the milestone's causal claim leaned on. They are all rates
now, and the column headers say ``/1k`` so no reader has to guess which.

**No row in this table is comparable to any pre-Milestone-9 figure, and it is worth
saying why twice.** These arms differ from ``configs/default.yaml`` in **two** ways, not
one: the reproduction block, and ``identity.visible: false``. The identity channel is
off because ``IDENTITY_DIM`` is 8 and the Prey team already starts at 8, so one dormant
Prey row makes the roster undescribable by Milestone 8's one-hot -- a collision between
two shipped milestones rather than a choice, and the alternative (widening
``IDENTITY_DIM``) would retire every existing checkpoint to buy permanently-zero columns
in the default arena. This report used to assert only that the two arms' identity blocks
**match each other**, which is satisfied just as well by both being on. It now asserts
that both are off and prints it, because a reader quoting a row against a Milestone 8
figure would be comparing across two changed variables while believing there was one.

**The mechanism behind the trained/random gap is UNRESOLVED and this report does not
name one.** It used to print, as fact, that the gap was the feeding rate reaching the
mating predicate's energy threshold. Three measurements rule that out; a joint-coupling
replacement is in tension with one of them. What is printed instead is the measured
breakdown and the label. See the closing block of :func:`main`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.envs.observation import PREDATOR, PREY
from src.envs.rewards import OFFSPRING_REWARD

ARMS = ("m9_stage_a", "m9_stage_b")
SEEDS = (0, 1, 2)
RUNS = Path("runs")
# Team roster sizes on these arms: the live population plus the dormant slots. Team
# return is normalized by the ROSTER in ``MAPPOTrainer._run_episode``, not by the live
# count, so this is the divisor the payout arithmetic below has to use.
ROSTER = {"predator": 8, "prey": 16}
# Columns a reward rule cannot reach. Anything not here and not a return column is left
# out of the invariant on purpose rather than by omission -- add one and say why.
BEHAVIOURAL = (
    "episodes",
    "episode_length",
    "captures",
    "grazes",
    "evasions",
    "strikes_landed",
    "failed_births",
    "matings",
    "mating_attempts",
    "predator_births",
    "prey_births",
    "predator_newborn_survivors",
    "prey_newborn_survivors",
    "predator_survivors",
    "prey_survivors",
    "predator_starvations",
    "prey_starvations",
    "predator_live_agent_steps",
    "prey_live_agent_steps",
    "predator_survivor_energy",
    "prey_survivor_energy",
)


def summary(arm: str, seed: int) -> dict:
    """Return one run's ``summary.json``."""
    return json.loads((RUNS / arm / f"seed{seed}" / "summary.json").read_text())


def live_agent_steps(phase: dict, team: str | None = None) -> float:
    """Return the phase's live agent-steps, for one team or for the whole arena.

    ``_aggregate`` sums this column rather than averaging it, because it is a
    denominator: a mean of per-episode counts cannot normalize a total taken over all of
    them. Everything above divides by it.
    """
    if team is not None:
        return float(phase[f"{team}_live_agent_steps"])
    return float(phase["predator_live_agent_steps"] + phase["prey_live_agent_steps"])


def per_1k(value: float, phase: dict, team: str | None = None) -> float:
    """Return a per-episode mean as a rate per 1,000 live agent-steps.

    ``value`` is what ``_aggregate`` reports: a mean over the phase's episodes. Times
    ``episodes`` it is the phase total, and over the summed live agent-steps it is a
    rate that does not move with how many agents happened to be alive to produce it. A
    per-episode figure does: this arm's population falls to a third of its start inside
    an episode, and the two arms' episode lengths differ (200 against 183), so an
    episode that lost its Prey early contributes fewer chances at everything and still
    counts as one episode.

    ``team`` picks that team's own live agent-steps, which is the right denominator for
    a per-team death count -- a team's starvations are bounded by its own population and
    by nothing about the other's. Everything arena-wide uses the total, which is also
    the denominator ``birth/1k`` used before this report had any other rate in it, so
    the births column is unchanged by the renormalisation.
    """
    steps = live_agent_steps(phase, team)
    return 1000.0 * value * phase["episodes"] / steps if steps else float("nan")


def birth_rate(phase: dict) -> float:
    """Return births per 1,000 live agent-steps, over both teams."""
    return per_1k(phase["predator_births"] + phase["prey_births"], phase)


def check_one_variable(a: dict, b: dict, seed: int) -> None:
    """Assert the two arms' recorded configs differ in ``offspring_credit`` alone.

    And that the identity channel is **off on both**, which is a separate statement from
    the two blocks matching. Matching is satisfied just as well by both being on, so
    this function used to establish that the arms agreed about identity without
    establishing what they agreed on -- while every row of the table
    below was two variables away from any pre-Milestone-9 arm rather than one. The
    decision itself is correct and is not being revisited here: ``IDENTITY_DIM`` is 8,
    the Prey team starts at 8, and one dormant Prey row makes Milestone 8's one-hot
    unable to describe the roster. What was missing is the reader being told.
    """
    for block in ("env", "metabolism", "ppo", "traits", "carcass", "identity"):
        assert a["config"][block] == b["config"][block], (seed, block)
    for arm, run in (("stage_a", a), ("stage_b", b)):
        assert run["config"]["identity"]["visible"] is False, (
            f"seed{seed}: {arm} recorded identity.visible="
            f"{run['config']['identity']['visible']!r}. Both arms are supposed to have "
            "the channel OFF -- forced, because one dormant Prey row makes the roster "
            "larger than IDENTITY_DIM -- and the report says so in its header. An arm "
            "with it on is a third variable nobody accounted for."
        )
    moved = [
        key
        for key in a["config"]["reproduction"]
        if a["config"]["reproduction"][key] != b["config"]["reproduction"][key]
    ]
    assert moved == ["offspring_credit"], (seed, moved)
    assert a["config"]["reproduction"]["offspring_credit"] is False, seed
    assert b["config"]["reproduction"]["offspring_credit"] is True, seed
    assert a["eval_layout_seeds"] == b["eval_layout_seeds"], seed


def check_control_cross_check(a: dict, b: dict, seed: int) -> tuple[int, int]:
    """Assert the controls agree on behaviour and differ by exactly the paid births.

    Returns ``(behavioural columns compared, return columns compared)`` so the caller
    can
    print the sizes rather than assert into silence.
    """
    left, right = a["baseline_uniform_random"], b["baseline_uniform_random"]
    assert set(left) == set(right), seed
    for column in BEHAVIOURAL:
        assert left[column] == right[column], (
            f"seed{seed}: the two arms' uniform-random controls disagree on "
            f"{column!r} -- {left[column]} against {right[column]}. A uniform-random "
            "policy cannot read a reward rule, and offspring_credit touches only the "
            "reward, so every behavioural column must be bit-identical. Either the "
            "arms differ in something other than the payout, or the payout reached "
            "the arena."
        )
    for team, roster in ROSTER.items():
        # Both parents are credited a full OFFSPRING_REWARD, so one birth pays two
        # credits, and team return is the sum over the roster's slots.
        expected = OFFSPRING_REWARD * 2.0 * left[f"{team}_births"] / roster
        moved = right[f"{team}_return"] - left[f"{team}_return"]
        # 1e-6 rather than exact: the return is accumulated through a float32
        # scratch array in ``MAPPOTrainer._run_episode`` and then divided by the
        # roster, so the sum of ~180 steps of float32 additions lands a few parts in
        # 1e9 from the float64 arithmetic here. Measured worst deviation over the
        # three seeds is 3.8e-09, which is 260x inside this bound; a payout to one
        # parent instead of two would be off by 50%.
        assert abs(moved - expected) < 1e-6, (
            f"seed{seed}: the {team} control's return moved by {moved} where the "
            f"credited births predict {expected} "
            f"({left[f'{team}_births']} births x 2 parents x {OFFSPRING_REWARD} over a "
            f"roster of {roster}). Either the reward is not paid to both parents, or "
            "something other than the payout moved with it."
        )
        assert moved > 0.0, (
            f"seed{seed}: the {team} control's return did not move at all, so "
            "offspring_credit never reached the arena and Stage B is Stage A"
        )
    return len(BEHAVIOURAL), 2 * len(ROSTER)


REFUSAL_CAUSES = (
    "refused_pregnant",
    "refused_energy",
    "refused_cooldown",
    "refused_taken",
    "ready_without_partner",
)


def report_refusals(data: dict) -> None:
    """Print the refusal breakdown, or say plainly that these runs pre-date it.

    M9.6 required this breakdown by name. The arena accumulated it from the first commit
    and then threw it away: none of the five causes reached ``summary.json``, so the one
    instrument that can say *why* a birth rate moved lived inside a single episode and
    was discarded at its end. It is persisted now -- ``ReproductionCounters`` ->
    ``EpisodeStats`` -> ``_aggregate`` -> ``summary.json`` and ``metrics.csv``.

    **The six committed summaries pre-date those fields and are deliberately not
    regenerated.** Re-running the arms is a known next step rather than something this
    report does, so this function detects the absence and says so rather than printing
    zeros, which would read as "nothing was ever refused" -- the exact confusion the
    breakdown exists to prevent.
    """
    missing = [
        f"{arm}/seed{seed}"
        for arm in ARMS
        for seed in SEEDS
        if any(cause not in data[arm][seed]["final_eval"] for cause in REFUSAL_CAUSES)
    ]
    if missing:
        print(
            "refusal breakdown: NOT PRESENT in these runs' summary.json. All "
            f"{len(missing)} arm-seeds pre-date the fields, which reach "
            "summary.json and metrics.csv from this commit onward. The counts are "
            "ABSENT rather than zero, and re-running the six arms to fill them in "
            "is a next step. What is known about the mechanism today is "
            "out-of-band, and it is tagged as such at the end of this report."
        )
        print()
        return
    header = f"{'arm':8s} {'seed':4s} {'phase':6s} " + " ".join(
        f"{cause.replace('refused_', 'ref_'):>16s}/1k" for cause in REFUSAL_CAUSES
    )
    print(header)
    print("-" * len(header))
    for arm in ARMS:
        for seed in SEEDS:
            for phase, tag in (
                ("final_eval", "train"),
                ("baseline_uniform_random", "rand"),
            ):
                p = data[arm][seed][phase]
                cells = " ".join(
                    f"{per_1k(p[cause], p):19.3f}" for cause in REFUSAL_CAUSES
                )
                print(f"{arm[3:]:8s} {seed:<4d} {tag:6s} {cells}")
    print()


def verdict(gaps: list[float], spread: float) -> str:
    """Return the direction three seeds carry, by this project's own convention.

    No significance testing on three seeds: direction agreement plus the measured
    spread, and a gap smaller than the within-arm between-seed range carries nothing at
    all.
    """
    if not (all(gap > 0 for gap in gaps) or all(gap < 0 for gap in gaps)):
        return "SEEDS DISAGREE"
    if max(abs(gap) for gap in gaps) <= spread:
        return "gap<=spread"
    return "UP on 3/3" if gaps[0] > 0 else "DOWN on 3/3"


def main() -> int:
    """Print the per-seed staging table and return non-zero if an invariant broke."""
    data = {arm: {seed: summary(arm, seed) for seed in SEEDS} for arm in ARMS}
    behavioural = returns = 0
    for seed in SEEDS:
        a, b = data[ARMS[0]][seed], data[ARMS[1]][seed]
        check_one_variable(a, b, seed)
        columns, payouts = check_control_cross_check(a, b, seed)
        behavioural += columns
        returns += payouts
    print(
        f"control cross-check: {behavioural} behavioural columns over {len(SEEDS)} "
        f"seeds, 0 differ; {returns} return columns, all moved by exactly the credited "
        "births. Asserted, not printed."
    )
    print(
        "identity.visible is FALSE on both arms and all three seeds, asserted "
        "above. "
        "With the doubled roster that is TWO differences from configs/default.yaml, so "
        "no row below is comparable to any pre-Milestone-9 figure."
    )
    print()

    # Every accumulating column is a rate per 1,000 live agent-steps. ``pop end``,
    # ``end/start`` and ``newborn`` are not rates and are not renormalized: they are
    # states read at truncation, not totals accumulated over an episode, and dividing a
    # survivor count by the agent-steps that produced it would mean nothing.
    #
    # Which denominator, said once so no column has to be guessed at: ``starvP`` and
    # ``starvY`` divide by that team's OWN live agent-steps, because a team's
    # starvations are bounded by its own population; every other rate divides by the
    # arena total, including ``caps``, which is the denominator ``birth/1k`` has always
    # used and is what keeps the columns comparable to each other.
    header = (
        f"{'arm':8s} {'seed':4s} {'phase':6s} {'birth/1k':>9s} {'fail/1k':>8s} "
        f"{'mate/1k':>8s} {'attem/1k':>9s} {'pop end':>8s} "
        f"{'end/start':>10s} {'newborn':>8s} {'starvP/1k':>10s} {'starvY/1k':>10s} "
        f"{'caps/1k':>8s} {'graze/1k':>9s}"
    )
    print(header)
    print("-" * len(header))
    rates: dict[tuple[str, str], list[float]] = {}
    grazes: dict[tuple[str, str], list[float]] = {}
    attempts: dict[tuple[str, str], list[float]] = {}
    for arm in ARMS:
        for seed in SEEDS:
            run = data[arm][seed]
            start = (
                run["config"]["env"]["num_predators"] + run["config"]["env"]["num_prey"]
            )
            for phase, tag in (
                ("final_eval", "train"),
                ("baseline_uniform_random", "rand"),
            ):
                p = run[phase]
                rate = birth_rate(p)
                rates.setdefault((arm, tag), []).append(rate)
                grazes.setdefault((arm, tag), []).append(per_1k(p["grazes"], p))
                attempts.setdefault((arm, tag), []).append(
                    per_1k(p["mating_attempts"], p)
                )
                pop = p["predator_survivors"] + p["prey_survivors"]
                newborn = p["predator_newborn_survivors"] + p["prey_newborn_survivors"]
                print(
                    f"{arm[3:]:8s} {seed:<4d} {tag:6s} {rate:9.3f} "
                    f"{per_1k(p['failed_births'], p):8.3f} "
                    f"{per_1k(p['matings'], p):8.3f} "
                    f"{per_1k(p['mating_attempts'], p):9.3f} "
                    f"{pop:8.3f} {pop / start:10.3f} {newborn:8.3f} "
                    f"{per_1k(p['predator_starvations'], p, PREDATOR):10.3f} "
                    f"{per_1k(p['prey_starvations'], p, PREY):10.3f} "
                    f"{per_1k(p['captures'], p):8.3f} "
                    f"{per_1k(p['grazes'], p):9.3f}"
                )
    print()
    report_refusals(data)
    trained_a, trained_b = rates[(ARMS[0], "train")], rates[(ARMS[1], "train")]
    spread = max(trained_a) - min(trained_a)
    gaps = [b - a for a, b in zip(trained_a, trained_b)]
    print("Stage B against Stage A, paired by seed, births per 1,000 live agent-steps:")
    print(
        "  "
        + "  ".join(f"{gap:+.3f}" for gap in gaps)
        + f"   against Stage A's own between-seed range of {spread:.3f}"
        + f"  ->  {verdict(gaps, spread)}"
    )
    control_gaps = [t - c for t, c in zip(trained_a, rates[(ARMS[0], "rand")])]
    print(
        "Stage A against its own uniform-random control, which is what identifies the "
        "confound:"
    )
    print(
        "  "
        + "  ".join(f"{gap:+.3f}" for gap in control_gaps)
        + "   -- the UNPAID arm is already above its control on every seed, so whatever"
    )
    print("     produces that rise, OFFSPRING_REWARD is not it.")
    print()
    explain_the_unresolved_mechanism(rates, grazes, attempts)
    return 0


def explain_the_unresolved_mechanism(
    rates: dict[tuple[str, str], list[float]],
    grazes: dict[tuple[str, str], list[float]],
    attempts: dict[tuple[str, str], list[float]],
) -> None:
    """Print the measured breakdown of the trained/random gap, and label it unresolved.

    This block used to print one sentence as fact: that the gap was "the feeding rate
    reaching the mating predicate's energy threshold". Three measurements rule that out.
    Refusal shares are flat between the trained and random policies -- 65.6% against
    65.8% -- the conjunction the mating predicate actually needs is *lower* for the
    trained policy on 3/3 seeds, and relaxing ``mating_energy`` from 60 to 40 to 25
    **widens** the trained/random gap instead of closing it, which a marginal energy
    gate cannot do.

    The obvious replacement is not printed either, and that is deliberate. A joint
    coupling scaling as the square of the feeding rate fits two of the numbers well
    (conversion ratio 1.96 against a P(fed)^2 ratio of 2.02) and is in tension with the
    third: under a joint-feeding story, handing the random policy a cheap gate should
    have multiplied its births, and it barely moved them. Swapping one printed causal
    claim for another that is also contradicted by the evidence is how the first one got
    here.

    So what is printed is the breakdown that this report can regenerate from the runs'
    own artifacts, the label UNRESOLVED, and the out-of-band measurements tagged as
    out-of-band. The three ruling-out measurements above and the proximity statistic
    below were made separately and are **not reproduced here** -- two of them need
    instrumentation these summaries do not carry and the third needs a re-run, which
    this report deliberately does not do.
    """
    print("WHAT PRODUCES THE TRAINED/RANDOM GAP: **UNRESOLVED.**")
    print()
    print("Regenerated from the runs' own artifacts, per 1,000 live agent-steps:")
    for label, series in (
        ("births", rates),
        ("grazes", grazes),
        ("attempts", attempts),
    ):
        for arm in ARMS:
            trained, control = series[(arm, "train")], series[(arm, "rand")]
            ratios = [t / c if c else float("nan") for t, c in zip(trained, control)]
            print(
                f"  {label:9s} {arm[3:]:8s} trained "
                + " ".join(f"{value:8.3f}" for value in trained)
                + "   random "
                + " ".join(f"{value:8.3f}" for value in control)
                + "   x"
                + "/".join(f"{value:.2f}" for value in ratios)
            )
    print()
    for line in NOTES:
        print(line)


# Printed verbatim under the table above. Held as lines rather than assembled from
# sentences because every one of them is either a number this report regenerated or a
# measurement made somewhere else and tagged as such, and the distinction has to survive
# editing.
NOTES = (
    "  The third row group first. `attempts/1k` -- a living female with a male of",
    "  her own team inside mating_range -- is the ONLY proximity statistic these",
    "  artifacts carry, and on Stage A it is higher for the trained policy on seeds",
    "  0 and 2 and lower on seed 1. So the committed summaries support no proximity",
    "  direction at all, in either story. Anything stronger about proximity is",
    "  out-of-band evidence and is tagged below.",
    "",
    "  RULED OUT -- the marginal energy gate. Eleventh Inspector run, out of band,",
    "  NOT regenerated here: refusal shares are flat at 65.6% trained against 65.8%",
    "  random; the conjunction the mating predicate needs is LOWER for the trained",
    "  policy on 3/3 seeds; and relaxing mating_energy 60 -> 40 -> 25 WIDENS the",
    "  trained/random gap instead of closing it, which a marginal gate cannot do.",
    "",
    "  NOT ADOPTED -- a joint coupling in the square of the feeding rate. It fits",
    "  two of the numbers well (conversion ratio 1.96 against a P(fed)^2 ratio of",
    "  2.02) and is in tension with the third: under a joint-feeding story, handing",
    "  the random policy a cheap gate should have multiplied its births, and it",
    "  barely moved them. Printing it here would replace one unsupported causal",
    "  claim with another.",
    "",
    "  SURVIVES ALL THREE (same source, same tag): the trained policy is WORSE at",
    "  standing near a viable mate than a random one and still produces roughly",
    "  twice the births. The second half of that is regenerated above -- the birth",
    "  ratio runs 1.45x to 2.00x over the six arms. The first half is not, and",
    "  cannot be from these artifacts: `attempts/1k` is proximity without the",
    "  energy and cooldown predicates in it, and the persisted refusal breakdown",
    "  that would settle it is absent from runs that pre-date it.",
    "",
    "  NEXT STEP, not done here: re-run the six arms so the persisted refusal",
    "  breakdown lands in summary.json, and re-measure the proximity conjunction",
    "  from it.",
)


if __name__ == "__main__":
    sys.exit(main())
