"""Milestone 3d: the swing-price sweep table, with the discriminator it was
written to answer.

The experiment is a hypothesis test with two survivors from Milestone 3c:

1. **Predators cannot aim.** The first-order skill is missing, so coordination is
   a second-order strategy over something that does not exist yet.
2. **A swing is free.** Through 3c the only cost of a strike was a 10 step
   cooldown, so at a 9.5% hit rate the return to gating the trigger was near zero
   *by construction*, and the measured discipline may already be near-optimal.

Charging for the swing separates them. Making the strike easier to land does not,
which is why nothing here touches the arc, the range or the damage.

**The discriminator, fixed before the runs existed.** As the price rises,
hypothesis 2 is supported if the trigger-discipline
ratio ``P(fire | prey in wedge) / P(fire | no target)`` -- measured **off cooldown**
and read **against the uniform-random control at the same price** -- rises
materially above 3c's 1.36x, and the hit rate per attempt rises with it.
Hypothesis 1 is supported if attempts per episode fall while the discipline ratio
stays flat and the hit rate does not move: Predators swinging *less* rather than
*more selectively*.

**A fall in attempts alone proves nothing**, and there is a third way to produce
one that neither hypothesis covers: the price can refuse a swing outright when a
Predator cannot afford it. That is not discipline, it is the gate, so
``refused/ep`` is printed beside ``attempts/ep`` everywhere and neither is quoted
without the other.

Every ratio is printed in all three conventions, because they disagree and the
disagreement is the finding: ``per seed`` (one seed has pointed the other way
before), ``ratio of means`` (the convention Milestone 3c's 1.293 is quoted under,
so it is the one an updated figure must be compared against), and ``pooled``
(every predator step in one denominator, which is honest when the seeds contribute
unequal samples -- they do).

The control column is the uniform-random policy **re-measured at each price**, not
carried over from the control arm: the affordability gate changes which pulls
resolve, so a random policy's own ratio moves with the price and comparing against
the price-zero control would credit that shift to the treatment.

Run: ``python -m scripts.m3d_cost_report``
"""

from __future__ import annotations

import numpy as np

import torch

from scripts.m3c_diagnosis import collect
from scripts.m3d_cost_sweep import (
    LEVELS,
    MEASURED_SWING_VALUE,
    REALIZED_SWING_VALUE,
    level_tag,
)
from scripts.viewer_behaviour_probe import EVAL_SEEDS, Probe, build_env, run_episode
from src.envs.observation import PREDATOR
from src.visualization.run_loader import resolve_env_config, resolve_metabolism_config

SEEDS = (0, 1, 2)
# Independent action draws for the uniform-random control, over the *same* twelve
# layouts. One draw gives the control only ~60 wedge-steps off cooldown, and the
# resulting standard error on its ratio is about +-0.22 -- larger than the
# differences between levels that the headline figure divides by it. Five draws is
# the cheapest fix that does not change the layouts: a random policy costs no
# forward pass, and draw 0 reproduces the single-draw control exactly, so the
# enlarged control contains the old one rather than replacing it.
CONTROL_DRAWS = 5
# The columns the discriminator is read off, in the order they are argued.
HEADLINE = (
    "attempts/ep",
    "refused/ep",
    "discipline",
    "hit rate",
    "killers/kill (cyc)",
)


def arm(cost: float, seed: int) -> str:
    """Return the run directory for one price and seed."""
    return f"runs/m3d_cost_{level_tag(cost)}/seed{seed}"


def collect_control(run: str) -> Probe:
    """Return a uniform-random probe over ``CONTROL_DRAWS`` draws of the same layouts.

    The control has to be re-measured at every price, not carried over from the
    price-zero arm: the affordability gate decides which pulls resolve, so a policy
    that cannot condition on anything still moves with the price. It also has to be
    measured on enough steps to divide by, which one draw is not.
    """
    config = resolve_env_config(run)
    torch.manual_seed(0)
    env = build_env(run)
    probe = Probe(config.num_predators, config.num_prey)
    for draw in range(CONTROL_DRAWS):
        rng = np.random.default_rng(draw)
        for seed in EVAL_SEEDS:
            run_episode(env, probe, None, seed, rng, sample=True)
    env.close()
    return probe


def ratio_standard_error(counts: dict[str, float], prefix: str) -> float:
    """Return the standard error of one discipline ratio, from its two binomials.

    Both terms are needed and the wedge one dominates: the no-target denominator
    runs to thousands of steps while the wedge one is in the low hundreds, which is
    why a ratio quoted to four digits is not a ratio known to four digits.
    """
    fires_wedge = counts[f"{prefix}wedge_fires"]
    steps_wedge = max(counts[f"{prefix}wedge_steps"], 1.0)
    fires_none = counts[f"{prefix}none_fires"]
    steps_none = max(counts[f"{prefix}none_steps"], 1.0)
    p_wedge = fires_wedge / steps_wedge
    p_none = fires_none / steps_none
    if p_wedge <= 0.0 or p_none <= 0.0:
        return float("nan")
    relative = (1.0 - p_wedge) / (p_wedge * steps_wedge)
    relative += (1.0 - p_none) / (p_none * steps_none)
    return (p_wedge / p_none) * float(np.sqrt(relative))


def raw(probe) -> dict[str, float]:
    """Return one probe's unreduced counters, so pooling is done once and visibly."""
    wedge = np.asarray(probe.ready_with_target, dtype=np.float64)
    none = np.asarray(probe.ready_without_target, dtype=np.float64)
    rich_wedge = np.asarray(probe.afford_with_target, dtype=np.float64)
    rich_none = np.asarray(probe.afford_without_target, dtype=np.float64)
    energy = np.asarray(probe.predator_energy, dtype=np.float64)
    return {
        "afford_wedge_fires": float(rich_wedge.sum()),
        "afford_wedge_steps": float(rich_wedge.size),
        "afford_none_fires": float(rich_none.sum()),
        "afford_none_steps": float(rich_none.size),
        "ambiguous": float(probe.ambiguous_ready),
        # Predator steps spent on an empty stomach. A Predator at zero energy can
        # never afford a swing at any non-zero price, so this is the mechanical
        # part of any fall in attempts and it is not trigger discipline.
        "empty_steps": float((energy <= 0.0).sum()),
        "live_steps": float(energy.size),
        "episodes": float(probe.episodes),
        "attempts": float(probe.triggers.attempts.sum()),
        "hits": float(probe.triggers.hits.sum()),
        "refused": float(probe.refused_pulls),
        "kills": float(probe.captures),
        "wedge_fires": float(wedge.sum()),
        "wedge_steps": float(wedge.size),
        "none_fires": float(none.sum()),
        "none_steps": float(none.size),
        "killers": float(np.sum(probe.killers_within_cycle)),
        "victims": float(len(probe.killers_within_cycle)),
        "starvations": float(probe.starvations[PREDATOR]),
        "survivors": float(np.sum(probe.survivors[PREDATOR])),
    }


def derive(counts: dict[str, float], capture_energy: float) -> dict[str, float]:
    """Reduce raw counters to the reported quantities.

    Taking one function over the counters is what makes ``pooled`` and ``per seed``
    the same arithmetic on different denominators rather than two derivations that
    can disagree.
    """
    episodes = max(counts["episodes"], 1.0)
    attempts = max(counts["attempts"], 1.0)
    fire_wedge = counts["wedge_fires"] / max(counts["wedge_steps"], 1.0)
    fire_none = counts["none_fires"] / max(counts["none_steps"], 1.0)
    rich_wedge = counts["afford_wedge_fires"] / max(counts["afford_wedge_steps"], 1.0)
    rich_none = counts["afford_none_fires"] / max(counts["afford_none_steps"], 1.0)
    return {
        "attempts/ep": counts["attempts"] / episodes,
        # Off-cooldown pulls the price refused outright. Not attempts, and not
        # discipline either: a pull that could not be paid for is the gate, not a
        # decision, and a fall in attempts is uninterpretable without it.
        "refused/ep": counts["refused"] / episodes,
        "discipline": fire_wedge / fire_none if fire_none else float("nan"),
        # The same ratio over the steps where the swing was certainly affordable as
        # well as off cooldown. Pricing a swing reintroduces the dilution the
        # cooldown restriction removed, and it grows with the price, so reading only
        # the column above would bias the sweep against its own treatment.
        "discipline (afford)": rich_wedge / rich_none if rich_none else float("nan"),
        "hit rate": counts["hits"] / attempts,
        "P(fire|wedge)": fire_wedge,
        "P(fire|none)": fire_none,
        "n wedge": counts["wedge_steps"],
        "n none": counts["none_steps"],
        "n wedge afford": counts["afford_wedge_steps"],
        "ready, affordability unknown": counts["ambiguous"],
        "P(pred on empty)": counts["empty_steps"] / max(counts["live_steps"], 1.0),
        "discipline SE": ratio_standard_error(counts, ""),
        "kills/ep": counts["kills"] / episodes,
        # The calibration check, re-run on what the arm actually did: the energy an
        # attempt returned in expectation. A price above this is a level where
        # swinging does not pay and nothing can be learned from the attempt count.
        "EV/attempt": capture_energy * counts["kills"] / attempts,
        "killers/kill (cyc)": (
            counts["killers"] / counts["victims"] if counts["victims"] else float("nan")
        ),
        "victims": counts["victims"],
        "pred starved/ep": counts["starvations"] / episodes,
        "pred survivors": counts["survivors"] / episodes,
    }


def add(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    """Return the element-wise sum of two counter dicts."""
    return {key: left[key] + right[key] for key in left}


def report_level(cost: float) -> dict[str, float]:
    """Measure and print one price level, and return its pooled readings."""
    runs = [arm(cost, seed) for seed in SEEDS]
    capture_energy = resolve_metabolism_config(runs[0]).capture_energy
    assert (
        resolve_metabolism_config(runs[0]).strike_energy_cost == cost
    ), f"{runs[0]} was not trained at strike_energy_cost={cost}"
    trained = [raw(collect(run, True)) for run in runs]
    # The control is re-measured here rather than carried over from the price-zero
    # arm: the affordability gate changes which pulls resolve, so a policy that
    # cannot condition on anything still moves with the price.
    control = raw(collect_control(runs[0]))

    per_seed = [derive(counts, capture_energy) for counts in trained]
    pooled_counts = trained[0]
    for counts in trained[1:]:
        pooled_counts = add(pooled_counts, counts)
    pooled = derive(pooled_counts, capture_energy)
    control_read = derive(control, capture_energy)

    print()
    print(
        f"=== strike_energy_cost {cost}  "
        f"({cost / MEASURED_SWING_VALUE:.0%} of the nominal "
        f"{MEASURED_SWING_VALUE} energy per attempt, "
        f"{cost / REALIZED_SWING_VALUE:.0%} of the realized "
        f"{REALIZED_SWING_VALUE}) ==="
    )
    keys = list(per_seed[0])
    header = "".join(f"{f'seed{seed}':>12s}" for seed in SEEDS)
    print(f"{'':22s}{header}{'mean-of-seeds':>15s}{'pooled':>12s}{'random':>12s}")
    for key in keys:
        row = "".join(f"{reading[key]:12.4f}" for reading in per_seed)
        mean = float(np.mean([reading[key] for reading in per_seed]))
        print(
            f"{key:22s}{row}{mean:15.4f}{pooled[key]:12.4f}"
            f"{control_read[key]:12.4f}"
        )

    ratios = [reading["discipline"] for reading in per_seed]
    mean_wedge = float(np.mean([reading["P(fire|wedge)"] for reading in per_seed]))
    mean_none = float(np.mean([reading["P(fire|none)"] for reading in per_seed]))
    print(
        f"  discipline, ratio of means {mean_wedge / mean_none:.4f}   "
        f"mean of per-seed ratios {float(np.mean(ratios)):.4f}   "
        f"pooled {pooled['discipline']:.4f}"
    )
    print(
        f"  standard error, pooled {pooled['discipline SE']:.4f}   per seed "
        + "  ".join(f"{reading['discipline SE']:.4f}" for reading in per_seed)
    )
    print(
        f"  against the random control "
        f"({control_read['discipline']:.4f} +- {control_read['discipline SE']:.4f}, "
        f"n={control_read['n wedge']:.0f} wedge-steps over {CONTROL_DRAWS} draws): "
        f"ratio of means {mean_wedge / mean_none / control_read['discipline']:.4f}x   "
        f"pooled {pooled['discipline'] / control_read['discipline']:.4f}x"
    )
    afford_trained = pooled["discipline (afford)"]
    afford_control = control_read["discipline (afford)"]
    print(
        f"  on the affordable denominator: trained pooled {afford_trained:.4f}  "
        f"control {afford_control:.4f}  ratio {afford_trained / afford_control:.4f}x"
    )
    pooled["discipline vs control"] = pooled["discipline"] / control_read["discipline"]
    pooled["control discipline"] = control_read["discipline"]
    pooled["control SE"] = control_read["discipline SE"]
    pooled["ratio of means"] = mean_wedge / mean_none
    pooled["ratio of means vs control"] = (
        mean_wedge / mean_none / control_read["discipline"]
    )
    pooled["afford vs control"] = (
        pooled["discipline (afford)"] / control_read["discipline (afford)"]
    )
    pooled["per seed"] = ratios
    # The two counts behind the caveat in :func:`components`, kept off the table
    # above because they are provenance rather than findings. ``fires off cooldown``
    # is the numerator of the two component columns; ``pulls`` is what resolved plus
    # what the price refused. They are close and they are not equal, and the caveat
    # prints the gap rather than claiming an identity.
    pooled["fires off cooldown"] = (
        pooled_counts["wedge_fires"] + pooled_counts["none_fires"]
    )
    pooled["pulls"] = pooled_counts["attempts"] + pooled_counts["refused"]
    return pooled


def two_proportion_z(
    p_left: float, n_left: float, p_right: float, n_right: float
) -> float:
    """Return the standard errors separating two independent proportions.

    **Independent, and the per-step observations this is applied to are not.** See
    ``components`` and ``scripts/m3d_cluster_se.py``: the z this returns is a lower
    bound on the standard error rather than a measurement of it.
    """
    variance = p_left * (1.0 - p_left) / max(n_left, 1.0)
    variance += p_right * (1.0 - p_right) / max(n_right, 1.0)
    if variance <= 0.0:
        return float("nan")
    return (p_left - p_right) / float(np.sqrt(variance))


def components(summary: dict[float, dict[str, float]]) -> None:
    """Print the two probabilities the discipline ratio is made of.

    The ratio is the headline and the components are the finding. "Fires less" and
    "fires more selectively" are different statements about *which* of the two moved,
    and a ratio cannot tell them apart: cutting the numerator and the denominator
    equally leaves it where it was. Each is quoted with the standard errors
    separating it from the price-zero arm, because the two have wildly different
    sample sizes -- the wedge is the rare event and carries almost all the
    uncertainty in the ratio.

    **The z printed here is per step and is inflated by clustering. Do not quote
    it.** Every observation in these denominators is one predator on one decision
    step, and a predator firing at nothing on step 40 is overwhelmingly likely to
    still be doing it on step 41; the design effect measured against the episode
    runs from 2.1 to 14.6. ``scripts/m3d_cluster_se.py`` re-estimates the same
    proportions with the episode and with the seed as the cluster, and those are the
    numbers to quote. The column stays because deleting it would hide the size of the
    correction.
    """
    print()
    print("=== the components, pooled, against the price-zero arm ===")
    print("  z is PER STEP and inflated by within-episode clustering -- do not quote")
    print("  it. scripts/m3d_cluster_se.py is the clustered re-estimate.")
    base = summary[LEVELS[0]]
    print(
        f"{'price':>7s}{'P(fire|wedge)':>15s}{'n':>7s}{'z vs control':>14s}"
        f"{'P(fire|none)':>15s}{'n':>8s}{'z vs control':>14s}"
    )
    for cost in LEVELS:
        reading = summary[cost]
        z_wedge = two_proportion_z(
            reading["P(fire|wedge)"],
            reading["n wedge"],
            base["P(fire|wedge)"],
            base["n wedge"],
        )
        z_none = two_proportion_z(
            reading["P(fire|none)"],
            reading["n none"],
            base["P(fire|none)"],
            base["n none"],
        )
        print(
            f"{cost:7.2f}{reading['P(fire|wedge)']:15.4f}{reading['n wedge']:7.0f}"
            f"{z_wedge:14.2f}{reading['P(fire|none)']:15.4f}{reading['n none']:8.0f}"
            f"{z_none:14.2f}"
        )
    for line in (
        "Off-cooldown pulls per episode are NOT a behavioural quantity: a refused",
        "pull leaves the cooldown at zero, so it can be re-made on the very next",
        "step, while a resolved one buys ten steps of silence. P(fire | ready) is",
        "the quantity that is comparable across prices, and it is what these two",
        "columns are.",
        "'attempts plus refusals' is NOT the pull count, and the gap is printed",
        "rather than described as an identity. A pull made by a Predator that then",
        "starved during the same step is dropped from refusals -- run_episode",
        "excludes the dead from the expected set, because _mark_starvation runs",
        "before _resolve_triggers -- while the probe recorded the pull before the",
        "step and keeps it in the numerator of the two columns above:",
    ):
        print(f"  {line}")
    for cost in LEVELS:
        reading = summary[cost]
        fires = reading["fires off cooldown"]
        pulls = reading["pulls"]
        print(
            f"    {cost:5.2f}  fires off cooldown {fires:6.0f}   "
            f"attempts + refusals {pulls:6.0f}   "
            f"excess {fires / pulls - 1.0:+.2%}"
        )


def main() -> int:
    """Print every level, then the two discriminator columns side by side."""
    summary = {cost: report_level(cost) for cost in LEVELS}
    components(summary)

    print("\n=== the discriminator, pooled over 3 seeds x 12 held-out layouts ===")
    print(
        "fires less is attempts/ep falling; fires more selectively is discipline "
        "rising.\nNeither is readable without refused/ep: a pull the price refused "
        "is not a decision.\n"
    )
    columns = (
        ("attempts/ep", "attempts/ep"),
        ("refused/ep", "refused/ep"),
        ("discipline vs control", "discipline"),
        ("afford vs control", "afford/ctrl"),
        ("hit rate", "hit rate"),
        ("P(pred on empty)", "on empty"),
        ("kills/ep", "kills/ep"),
        ("EV/attempt", "EV/attempt"),
        ("killers/kill (cyc)", "killers/kill"),
        ("pred starved/ep", "pred starved"),
    )
    header = "".join(f"{label:>14s}" for _, label in columns)
    print(f"{'price':>7s}{header}")
    for cost in LEVELS:
        row = "".join(f"{summary[cost][key]:14.4f}" for key, _ in columns)
        print(f"{cost:7.2f}{row}")

    print()
    print("=== the same ratios with their uncertainty, pooled ===")
    for line in (
        "A ratio of two proportions is known no better than its rarer term, and the",
        "control is the rarest of all. It is statistically indistinguishable from 1.0",
        "at every price -- which is what a policy that cannot condition on the wedge",
        "must read -- so dividing by it costs more precision than it buys. Both",
        "readings are given because they disagree about significance and agree about",
        "direction.",
    ):
        print(f"  {line}")
    base = summary[LEVELS[0]]
    for cost in LEVELS:
        reading = summary[cost]
        raw_gap = reading["discipline"] - base["discipline"]
        raw_se = float(
            np.sqrt(reading["discipline SE"] ** 2 + base["discipline SE"] ** 2)
        )
        vs_se = reading["discipline vs control"] * float(
            np.sqrt(
                (reading["discipline SE"] / reading["discipline"]) ** 2
                + (reading["control SE"] / reading["control discipline"]) ** 2
            )
        )
        base_vs_se = base["discipline vs control"] * float(
            np.sqrt(
                (base["discipline SE"] / base["discipline"]) ** 2
                + (base["control SE"] / base["control discipline"]) ** 2
            )
        )
        gap = reading["discipline vs control"] - base["discipline vs control"]
        gap_se = float(np.sqrt(vs_se**2 + base_vs_se**2))
        raw_z = raw_gap / raw_se if raw_se else float("nan")
        vs_z = gap / gap_se if gap_se else float("nan")
        print(
            f"  {cost:5.2f}  uncontrolled {reading['discipline']:.4f}"
            f" +- {reading['discipline SE']:.4f}  ({raw_z:+5.2f} SE)"
            f"   vs control {reading['discipline vs control']:.4f}"
            f" +- {vs_se:.4f}  ({vs_z:+5.2f} SE)"
        )

    print("\nper-seed discipline ratios, off cooldown, before the control divide:")
    for cost in LEVELS:
        reading = summary[cost]
        values = "  ".join(f"{value:.4f}" for value in reading["per seed"])
        print(
            f"  {cost:5.2f}  {values}"
            f"   control {reading['control discipline']:.4f}"
            f"   ratio of means {reading['ratio of means']:.4f}"
            f"   vs control {reading['ratio of means vs control']:.4f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
