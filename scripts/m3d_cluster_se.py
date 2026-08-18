"""Milestone 3d: the component z-scores at the unit treatment is assigned on,
which is not the step.

``scripts/m3d_cost_report.py`` prints ``P(fire | no target)`` with a two-proportion
z built on thousands of *per-step* observations, and the -13.75 that produces was
once the headline figure. Those steps are not independent draws. One episode
is one policy interacting with one layout for up to 200 decision steps, and a
Predator that is firing at nothing on step 40 is overwhelmingly likely to still be
doing it on step 41; the -13.75 is the *most* clustering-inflated quantity in that
report rather than the one immune to it.

This is the correction, and it is a re-estimate of the same quantity rather than a
new one. Three units, widening:

* **step** -- what the report printed. Reproduced here so the gap is visible, and
  asserted against the report's own counters rather than compared by eye.
* **episode** -- 36 clusters per arm (3 seeds x 12 held-out layouts), ratio
  estimator with the delta-method variance. This is the honest unit for an
  observational read of within-arm behaviour.
* **seed** -- 3 clusters. Strictly the correct unit, because
  ``strike_energy_cost`` is assigned once per *run*: every episode inside one run
  shares one set of trained weights, so the run is the thing that was randomized.
  Three of anything establishes nothing on its own, which is the finding.

The per-episode counters are lifted out of the *same* probe pass that
``m3d_cost_report`` makes -- same env, same ``torch.manual_seed(0)``, same
``default_rng(0)``, snapshotted between episodes instead of re-collected -- so the
clusters sum to the pooled figures by construction and the assertion at the bottom
of :func:`episode_clusters` is what proves it. Re-collecting would have re-drawn
the sampled actions and produced a second set of numbers to reconcile.

Run: ``python -m scripts.m3d_cluster_se``
"""

from __future__ import annotations

import numpy as np

import torch

from scripts.m3d_cost_report import SEEDS, arm, raw
from scripts.m3d_cost_sweep import LEVELS
from scripts.viewer_behaviour_probe import EVAL_SEEDS, Probe, build_env, run_episode
from src.visualization.run_loader import load_team_policies, resolve_env_config

# The four counters every figure below is built from, and the two restrictions they
# are built on: ``ready`` is off cooldown, ``afford`` is off cooldown *and*
# certainly able to pay the price. Named once so the cluster arithmetic and the
# round-trip assertion cannot drift apart.
# Two-sided 5% critical value of Student's t on 11 degrees of freedom, which is
# the 12 episode clusters inside one seed minus one. Quoted because the "beyond two
# standard errors" reading is a normal-approximation one and 12 clusters do not
# earn it: a per-seed z of -2.17 clears 2.0 and does not clear this, so the two
# readings give 2 of 3 and 1 of 3 and the count is printed under both. A standard
# t table is the source; scipy is not a dependency of this project and adding one
# to print a constant would not be a fair trade.
T_CRITICAL_11_DF = 2.201
COUNTERS = (
    ("wedge", "ready_with_target"),
    ("none", "ready_without_target"),
    ("afford_wedge", "afford_with_target"),
    ("afford_none", "afford_without_target"),
)


def _totals(probe: Probe) -> dict[str, float]:
    """Return the running (fires, steps) of each counter as one flat dict."""
    totals: dict[str, float] = {}
    for name, attribute in COUNTERS:
        values = getattr(probe, attribute)
        totals[f"{name}_fires"] = float(np.sum(values))
        totals[f"{name}_steps"] = float(len(values))
    return totals


def episode_clusters(run: str) -> list[dict[str, float]]:
    """Return one arm's per-episode counters, as differences along one probe pass.

    The pass is ``m3c_diagnosis.collect``'s pass -- identical env, identical
    ``manual_seed(0)``, identical ``default_rng(0)``, episodes in the same order --
    with the probe's accumulators read between episodes. Nothing is re-drawn, so
    the clusters are a partition of the pooled counters rather than a second
    measurement of them, and the assertion below is an identity check on the
    partition rather than a tolerance.
    """
    config = resolve_env_config(run)
    policies = load_team_policies(run)
    torch.manual_seed(0)
    env = build_env(run)
    probe = Probe(config.num_predators, config.num_prey)
    rng = np.random.default_rng(0)
    clusters = []
    previous = _totals(probe)
    for seed in EVAL_SEEDS:
        run_episode(env, probe, policies, seed, rng, sample=True)
        current = _totals(probe)
        clusters.append({key: current[key] - previous[key] for key in current})
        previous = current
    env.close()
    pooled = raw(probe)
    for name, _ in COUNTERS:
        for suffix in ("fires", "steps"):
            key = f"{name}_{suffix}"
            assert previous[key] == pooled[key], (
                f"{run}: the episode clusters do not partition the pooled counter "
                f"{key}: {previous[key]} against {pooled[key]}"
            )
    return clusters


def pooled(clusters: list[dict[str, float]], name: str) -> tuple[float, float, float]:
    """Return ``(fires, steps, proportion)`` summed over a list of clusters."""
    fires = float(sum(cluster[f"{name}_fires"] for cluster in clusters))
    steps = float(sum(cluster[f"{name}_steps"] for cluster in clusters))
    return fires, steps, fires / steps if steps else float("nan")


def naive_variance(clusters: list[dict[str, float]], name: str) -> float:
    """Return the binomial variance the report printed.

    Every step an independent draw, which is the assumption under test.
    """
    _, steps, share = pooled(clusters, name)
    return share * (1.0 - share) / steps if steps else float("nan")


def cluster_variance(clusters: list[dict[str, float]], name: str) -> float:
    """Return the cluster-robust variance of the same proportion.

    ``p = sum f_c / sum s_c`` is a ratio estimator, so its variance comes from the
    delta method over the cluster residuals ``f_c - p * s_c`` rather than from the
    step count::

        Var(p) = n / (n - 1) * sum_c (f_c - p * s_c)^2 / S^2

    ``n`` counts the clusters that contributed at least one step to *this* stratum,
    not all of them: an episode in which no Predator was ever ready with a Prey in
    its wedge contributes a residual of exactly zero, and letting it inflate ``n``
    would shrink the variance for having sampled nothing.
    """
    _, steps, share = pooled(clusters, name)
    if not steps:
        return float("nan")
    sampled = [cluster for cluster in clusters if cluster[f"{name}_steps"] > 0.0]
    count = len(sampled)
    if count < 2:
        return float("nan")
    residuals = np.array(
        [
            cluster[f"{name}_fires"] - share * cluster[f"{name}_steps"]
            for cluster in sampled
        ],
        dtype=np.float64,
    )
    return float(count / (count - 1) * np.sum(residuals**2) / steps**2)


def split_by_seed(clusters: list[dict[str, float]]) -> list[list[dict[str, float]]]:
    """Return the episode clusters regrouped into one list per seed."""
    width = len(clusters) // len(SEEDS)
    assert width * len(SEEDS) == len(clusters), "the arm does not divide into its seeds"
    return [clusters[start : start + width] for start in range(0, len(clusters), width)]


def by_seed(clusters: list[dict[str, float]]) -> list[dict[str, float]]:
    """Collapse per-episode clusters to one cluster per seed.

    The unit ``strike_energy_cost`` was actually assigned on. Every episode inside a
    run shares one set of trained weights, so the run and not the episode is what
    was randomized -- and there are three of them.
    """
    return [
        {key: float(sum(cluster[key] for cluster in group)) for key in clusters[0]}
        for group in split_by_seed(clusters)
    ]


def difference_z(
    treated: list[dict[str, float]],
    base: list[dict[str, float]],
    name: str,
    variance,
) -> float:
    """Return the standard errors between one arm's proportion and the control's."""
    _, _, p_treated = pooled(treated, name)
    _, _, p_base = pooled(base, name)
    total = variance(treated, name) + variance(base, name)
    if not np.isfinite(total) or total <= 0.0:
        return float("nan")
    return float((p_treated - p_base) / np.sqrt(total))


def seed_shares(clusters: list[dict[str, float]], name: str) -> list[float]:
    """Return one proportion per seed, from that seed's own twelve episodes."""
    return [pooled([cluster], name)[2] for cluster in by_seed(clusters)]


def welch_t(left: list[float], right: list[float]) -> float:
    """Return Welch's t between two sets of per-seed proportions."""
    left_array = np.asarray(left, dtype=np.float64)
    right_array = np.asarray(right, dtype=np.float64)
    error = left_array.var(ddof=1) / left_array.size
    error += right_array.var(ddof=1) / right_array.size
    return float((left_array.mean() - right_array.mean()) / np.sqrt(error))


def paired_t(left: list[float], right: list[float]) -> float:
    """Return the paired t over the per-seed differences.

    Paired is the defensible one: seed 0's priced arm and seed 0's control arm share
    an initialization and a layout order, so the two columns are matched rather than
    independent samples. It also has fewer degrees of freedom -- 2 -- and reaching
    for it does not rescue the result.
    """
    gaps = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    return float(gaps.mean() / (gaps.std(ddof=1) / np.sqrt(gaps.size)))


def affordability_odds_ratio(clusters: list[dict[str, float]]) -> tuple[float, ...]:
    """Return the affordable share of ready steps, by stratum, and its odds ratio.

    The mechanism behind the hit-rate clause failing, and behind the numerator's
    "unchanged" reading not surviving the affordability control: a Predator with a
    Prey in its wedge is disproportionately broke, because it got there by hunting.
    An odds ratio below 1.0 says the wedge-ready steps are the poorer ones.
    """
    shares = []
    for restricted, ready in (("afford_wedge", "wedge"), ("afford_none", "none")):
        _, affordable, _ = pooled(clusters, restricted)
        _, total, _ = pooled(clusters, ready)
        shares.append(affordable / total if total else float("nan"))
    wedge, none = shares
    odds = (wedge / (1.0 - wedge)) / (none / (1.0 - none)) if 0.0 < none < 1.0 else 1.0
    return wedge, none, odds


def main() -> int:
    """Print the components at three units, and the affordability control."""
    arms = {
        cost: [
            cluster for seed in SEEDS for cluster in episode_clusters(arm(cost, seed))
        ]
        for cost in LEVELS
    }
    base = arms[LEVELS[0]]

    print("=== the components, pooled, at three units of analysis ===")
    for line in (
        "step   -- what m3d_cost_report prints, and the unit first reported on.",
        "episode-- 36 clusters per arm, ratio estimator with the delta method.",
        "seed   -- 3 clusters. The unit strike_energy_cost is actually assigned on.",
        "design effect is the episode variance over the step variance: how much of",
        "the step-level precision was double counting the same episode.",
    ):
        print(f"  {line}")
    for name, label in (("none", "P(fire|none)"), ("wedge", "P(fire|wedge)")):
        print(f"\n  {label}")
        print(
            f"{'price':>9s}{'p':>9s}{'n steps':>10s}{'z step':>10s}"
            f"{'z episode':>11s}{'z seed':>9s}{'design eff':>12s}"
        )
        for cost in LEVELS:
            clusters = arms[cost]
            _, steps, share = pooled(clusters, name)
            if cost == LEVELS[0]:
                print(
                    f"{cost:9.2f}{share:9.4f}{steps:10.0f}{'--':>10s}{'--':>11s}{'--':>9s}{'--':>12s}"
                )
                continue
            step_z = difference_z(clusters, base, name, naive_variance)
            episode_z = difference_z(clusters, base, name, cluster_variance)
            seed_z = difference_z(
                by_seed(clusters), by_seed(base), name, cluster_variance
            )
            effect = cluster_variance(clusters, name) / naive_variance(clusters, name)
            print(
                f"{cost:9.2f}{share:9.4f}{steps:10.0f}{step_z:10.2f}"
                f"{episode_z:11.2f}{seed_z:9.2f}{effect:12.2f}"
            )

    print("\n=== P(fire|none) per seed, and the two t-tests at n=3 ===")
    for cost in LEVELS[1:]:
        priced = seed_shares(arms[cost], "none")
        control = seed_shares(base, "none")
        falls = sum(1 for left, right in zip(priced, control) if left < right)
        per_seed_z = [
            difference_z(left, right, "none", cluster_variance)
            for left, right in zip(split_by_seed(arms[cost]), split_by_seed(base))
        ]
        print(
            f"  {cost:5.2f}  priced "
            + "  ".join(f"{v:.4f}" for v in priced)
            + "   control "
            + "  ".join(f"{v:.4f}" for v in control)
            + f"   falls on {falls} of {len(SEEDS)}"
        )
        print(
            "         per-seed episode-cluster z "
            + "  ".join(f"{v:+.2f}" for v in per_seed_z)
            + f"   beyond 2 SE: {sum(1 for v in per_seed_z if abs(v) > 2.0)}"
            f" of {len(SEEDS)}"
            f"   beyond t(11 df) {T_CRITICAL_11_DF}: "
            f"{sum(1 for v in per_seed_z if abs(v) > T_CRITICAL_11_DF)}"
            f" of {len(SEEDS)}"
        )
        print(
            f"         Welch t {welch_t(priced, control):+.2f} "
            f"  paired t {paired_t(priced, control):+.2f} on 2 df"
        )

    print("\n=== the same components restricted to certainly-affordable steps ===")
    for line in (
        "The priority-2 confound: does the price manufacture the fall in",
        "P(fire|none) by selecting which steps enter the denominator? Restricting",
        "both arms to the steps where the swing was certainly affordable answers it.",
        "It comes back negative for the denominator -- the fall gets larger -- and it",
        "does not leave the numerator's 'unchanged' reading standing.",
    ):
        print(f"  {line}")
    print(
        f"{'price':>9s}{'wedge all':>11s}{'wedge aff':>11s}{'none all':>10s}"
        f"{'none aff':>10s}{'n aff none':>12s}{'z aff step':>12s}{'z aff ep':>10s}"
    )
    for cost in LEVELS:
        clusters = arms[cost]
        _, _, wedge_all = pooled(clusters, "wedge")
        _, _, none_all = pooled(clusters, "none")
        _, afford_steps, wedge_afford = pooled(clusters, "afford_wedge")
        _, none_steps, none_afford = pooled(clusters, "afford_none")
        if cost == LEVELS[0]:
            step_z = float("nan")
            episode_z = float("nan")
        else:
            step_z = difference_z(clusters, base, "afford_none", naive_variance)
            episode_z = difference_z(clusters, base, "afford_none", cluster_variance)
        print(
            f"{cost:9.2f}{wedge_all:11.4f}{wedge_afford:11.4f}{none_all:10.4f}"
            f"{none_afford:10.4f}{none_steps:12.0f}{step_z:12.2f}{episode_z:10.2f}"
        )
    print("\n  affordable share of ready steps, and the asymmetry between them:")
    print(
        f"{'price':>9s}{'wedge':>9s}{'none':>9s}{'odds ratio':>12s}"
        f"{'all ready':>11s}{'NOT afford':>12s}"
    )
    for cost in LEVELS:
        clusters = arms[cost]
        wedge, none, odds = affordability_odds_ratio(clusters)
        # Both strata in one denominator: the share of ready steps on which the
        # trigger channel could certainly do something. Its complement is the share
        # of the sweep's own denominator that the price had turned into a no-op.
        affordable = sum(
            pooled(clusters, key)[1] for key in ("afford_wedge", "afford_none")
        )
        ready = sum(pooled(clusters, key)[1] for key in ("wedge", "none"))
        print(
            f"{cost:9.2f}{wedge:9.4f}{none:9.4f}{odds:12.4f}"
            f"{affordable / ready:11.4f}{1.0 - affordable / ready:12.4f}"
        )
    for line in (
        "The odds ratio walks monotonically back toward 1.0 as the price rises, in",
        "exactly the order the hit rate recovers: a Predator with a Prey in its wedge",
        "is disproportionately broke, so selectivity in *firing* stops mapping onto",
        "selectivity in *landed* swings. That is the mechanism behind the hit-rate",
        "clause failing, and it is measured rather than asserted.",
    ):
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
