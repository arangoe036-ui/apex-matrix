"""Measure how often the action clamp fired, and what it cost the log-prob.

The defect was `Actor.act` returning `raw.clamp(-1, 1)` alongside `log_prob(raw)`:
a pair describing two different events. Its size is a property of the action
distribution, not of any training run, so it is not reproducible from
`python -m src.algorithms.report` and is measured here instead.

Both log-probabilities are scored under the same unmoved policy, so the ratio
reported below is exactly the first-epoch PPO importance ratio the broken pair
would have produced, where the only correct value is 1. The ratio maximum is a
tail statistic and grows with sample size; the clamped fraction and the mean
log-prob gap are stable.

Run with ``python -m scripts.f10_sample_statistics``.
"""

from __future__ import annotations

import argparse

import torch

from src.agents.actor_critic import ACTION_HIGH, ACTION_LOW, OBS_DIM, ActorCritic


@torch.no_grad()
def sample_statistics(samples: int, seed: int) -> dict[str, float]:
    """Return the clamped fraction, mean log-prob gap and ratio range."""
    torch.manual_seed(seed)
    policy = ActorCritic()
    observations = torch.rand((samples, OBS_DIM), device=policy.device) * 2.0 - 1.0
    distribution = policy.distribution(observations)
    raw = distribution.sample()
    clamped = raw.clamp(ACTION_LOW, ACTION_HIGH)

    any_channel_clamped = (raw != clamped).any(dim=-1)
    log_prob_raw = distribution.log_prob(raw).sum(dim=-1)
    log_prob_clamped = distribution.log_prob(clamped).sum(dim=-1)
    # What PPO would have computed: the stored log-prob is the raw draw's, but
    # the action re-scored on the first epoch is the clamped one.
    ratio = (log_prob_clamped - log_prob_raw).exp()
    return {
        "samples": float(samples),
        "channels": float(policy.action_dim),
        "clamped_fraction": float(any_channel_clamped.float().mean()),
        "mean_abs_log_prob_gap": float((log_prob_clamped - log_prob_raw).abs().mean()),
        "ratio_min": float(ratio.min()),
        "ratio_max": float(ratio.max()),
    }


def main(argv: list[str] | None = None) -> dict[str, float]:
    """Print the three figures published for the clamp defect."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    stats = sample_statistics(args.samples, args.seed)
    print(
        f"{int(stats['samples'])} samples, {int(stats['channels'])} channels, "
        f"torch.manual_seed({args.seed}), committed log_std_init"
    )
    print(
        "fraction of samples with >=1 clamped channel : "
        f"{stats['clamped_fraction']:.4f}"
    )
    print(
        "mean |log pi(clamped) - log pi(raw)|         : "
        f"{stats['mean_abs_log_prob_gap']:.3f}"
    )
    print(
        "implied first-epoch ratio range              : "
        f"{stats['ratio_min']:.1f} -> {stats['ratio_max']:.1f}"
    )
    return stats


if __name__ == "__main__":
    main()
