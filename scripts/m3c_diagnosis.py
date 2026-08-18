"""Per-seed evidence for the two Milestone 3c diagnosis claims, in every convention.

Both claims came out of ``scripts/viewer_behaviour_probe.py`` as a single number,
and both numbers were wrong in the same way -- averaged over a population that
includes steps where the thing being measured cannot happen. This is the instrument
for the corrected figures, and it prints every seed and every averaging convention
so that no reader has to trust which one was used.

**The trigger.** ``P(fire | prey in wedge)`` against ``P(fire | no target)``
was accumulated on every predator step. ``_resolve_strikes`` discards a pull made
on cooldown, so on the majority of predator steps the trigger channel is a
behavioural no-op and conditioning on the wedge cannot pay anything. Including
those steps pulls the ratio toward 1.0. This is the identical dilution the
Milestone 3c work already caught and refused on ``killers per kill`` (raw 1.212
against 1.067 within one strike cycle) and did not apply one metric over.

**The targets.** ``distinct targets`` was sampled only while the prey roster
was still full, i.e. before any prey died, which excludes almost the whole period
it exists to measure: convergence on a *wounded* prey cannot happen until damage
lands. Reported here ungated and normalized by the live predator count, again
ungated but restricted to after the first wound, and in its original roster-gated
form, each with its sample count and mean episode step.

Three conventions are printed for every ratio because they disagree:

* ``per seed`` -- the ratio inside each seed. This is the one that shows seed 1
  pointing the other way.
* ``ratio of means`` -- the ratio of the mean-of-per-seed-means. This is the
  convention the earlier 1.090 was reported under, so it is the one an updated
  figure has to be compared against.
* ``pooled`` -- every predator step in every seed in one denominator. The honest
  aggregate when the seeds contribute unequal sample counts, which they do.

Run: ``python -m scripts.m3c_diagnosis``
"""

import numpy as np
import torch

from scripts.viewer_behaviour_probe import (
    EVAL_SEEDS,
    Probe,
    build_env,
    run_episode,
)
from src.visualization.run_loader import load_team_policies, resolve_env_config

# Repointed by Milestone 3d, and the run it names is the same policy. Adding
# ``strike_energy_cost`` to the metabolism block means every pre-3d run records an
# incomplete one, so ``resolve_metabolism_config`` now refuses ``runs/m3c_sight``
# exactly as it refuses ``runs/m3a_balance`` -- correctly, because a loader that
# decides for itself which missing rate is safe to default is the loader that
# already supplied four unsafe ones. Nothing is lost: at a price of 0.0 the swing
# charge is a no-op, and ``runs/m3d_cost_c000`` reproduces ``runs/m3c_sight`` in
# every training iteration, every evaluation episode and every weight --
# ``scripts/m3d_control_check.py`` is the assertion, not a claim in a comment.
RUNS = (
    "runs/m3d_cost_c000/seed0",
    "runs/m3d_cost_c000/seed1",
    "runs/m3d_cost_c000/seed2",
)


def collect(run, use_policy):
    """Return a probe run over the held-out layouts for one run directory."""
    config = resolve_env_config(run)
    policies = load_team_policies(run) if use_policy else None
    torch.manual_seed(0)
    env = build_env(run)
    probe = Probe(config.num_predators, config.num_prey)
    rng = np.random.default_rng(0)
    for seed in EVAL_SEEDS:
        run_episode(env, probe, policies, seed, rng, sample=True)
    env.close()
    return probe


def share(values):
    """Return ``(mean, count)`` for a list of 0/1 samples."""
    array = np.asarray(values, dtype=np.float64)
    return (float(array.mean()) if array.size else float("nan"), int(array.size))


def conventions(name, hit, miss):
    """Print a conditional-probability ratio under all three conventions.

    ``hit`` and ``miss`` are lists of per-probe ``(mean, count)`` pairs.
    """
    print(f"  {name}")
    for index, ((p_hit, n_hit), (p_miss, n_miss)) in enumerate(zip(hit, miss)):
        print(
            f"    seed{index}  P(fire|wedge) {p_hit:.4f} (n={n_hit:6d})  "
            f"P(fire|none) {p_miss:.4f} (n={n_miss:6d})  ratio {p_hit / p_miss:.4f}"
        )
    mean_hit = float(np.mean([p for p, _ in hit]))
    mean_miss = float(np.mean([p for p, _ in miss]))
    per_seed = float(np.mean([p / q for (p, _), (q, _) in zip(hit, miss)]))
    pooled_hit = float(np.sum([p * n for p, n in hit]) / np.sum([n for _, n in hit]))
    pooled_miss = float(np.sum([p * n for p, n in miss]) / np.sum([n for _, n in miss]))
    print(
        f"    ratio of means  {mean_hit:.4f} / {mean_miss:.4f} = "
        f"{mean_hit / mean_miss:.4f}"
    )
    print(f"    mean of per-seed ratios          = {per_seed:.4f}")
    print(
        f"    pooled          {pooled_hit:.4f} / {pooled_miss:.4f} = "
        f"{pooled_hit / pooled_miss:.4f}"
    )


def report_targets(label, probes):
    """Print the target columns, per seed and pooled, with sample provenance."""
    print(f"  {label}")
    rows = (
        ("ungated /pred", "distinct_per_predator", "distinct_steps"),
        ("post-wound /pred", "distinct_after_wound", "distinct_wound_steps"),
        ("roster-gated count", "distinct_rostered", "distinct_rostered_steps"),
    )
    for name, values_attr, steps_attr in rows:
        per_seed = []
        pooled_values = []
        pooled_steps = []
        for probe in probes:
            values = getattr(probe, values_attr)
            steps = getattr(probe, steps_attr)
            per_seed.append(float(np.mean(values)) if values else float("nan"))
            pooled_values.extend(values)
            pooled_steps.extend(steps)
        readings = "  ".join(f"{value:.4f}" for value in per_seed)
        print(
            f"    {name:19s} per seed {readings}  mean-of-seeds "
            f"{float(np.mean(per_seed)):.4f}  pooled "
            f"{float(np.mean(pooled_values)):.4f}  n={len(pooled_values):5d}  "
            f"mean episode step {float(np.mean(pooled_steps)):.2f}"
        )


if __name__ == "__main__":
    trained = [collect(run, True) for run in RUNS]
    control = collect(RUNS[0], False)

    print("R3 -- trigger conditioning, trained/sampled, 12 held-out layouts x 3 seeds")
    conventions(
        "all predator steps (as Milestone 3c reported it)",
        [share(probe.trigger_with_target) for probe in trained],
        [share(probe.trigger_without_target) for probe in trained],
    )
    conventions(
        "off cooldown only (steps where the trigger resolves)",
        [share(probe.ready_with_target) for probe in trained],
        [share(probe.ready_without_target) for probe in trained],
    )
    ready = [share(probe.ready_fraction)[0] for probe in trained]
    print(
        f"  trigger-ready fraction of predator steps: "
        f"{'  '.join(f'{value:.4f}' for value in ready)}  "
        f"mean {float(np.mean(ready)):.4f}"
    )
    wedge = [share(probe.wedge_opportunity)[0] for probe in trained]
    wedge_random = share(control.wedge_opportunity)[0]
    print(
        f"  P(prey in wedge) trained {'  '.join(f'{v:.4f}' for v in wedge)}  "
        f"mean {float(np.mean(wedge)):.4f}  random {wedge_random:.4f}  "
        f"ratio {float(np.mean(wedge)) / wedge_random:.3f}x"
    )
    all_steps = (
        share(control.trigger_with_target)[0] / share(control.trigger_without_target)[0]
    )
    off_cooldown = (
        share(control.ready_with_target)[0] / share(control.ready_without_target)[0]
    )
    print(
        f"  control ratio, all steps {all_steps:.4f}  "
        f"off cooldown {off_cooldown:.4f}"
    )

    print("\nR4 -- distinct nearest-prey targets")
    report_targets("trained/sampled, 3 seeds", trained)
    report_targets("uniform random control", [control])

    # The figure the negative result should lead with, in both conventions.
    # The pack table is a mean of per-seed means and does not say so; pooling by
    # victim weights each seed by how many prey it actually killed, which is the
    # honest aggregate when the three seeds killed 38, 13 and 22 of them.
    print("\nkillers per kill, mean-of-per-seed-means against pooled by victim")
    for name, attribute in (
        ("raw", "killers_per_victim"),
        ("within one strike cycle", "killers_within_cycle"),
    ):
        per_seed = [float(np.mean(getattr(p, attribute))) for p in trained]
        pooled = [v for p in trained for v in getattr(p, attribute)]
        counts = [len(getattr(p, attribute)) for p in trained]
        readings = "  ".join(f"{value:.4f}" for value in per_seed)
        print(
            f"  {name:23s} per seed {readings}  victims {counts}  "
            f"mean-of-seeds {float(np.mean(per_seed)):.4f}  "
            f"pooled {float(np.mean(pooled)):.4f}  n={len(pooled)}"
        )
