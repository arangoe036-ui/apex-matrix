"""Reproduce the first-iteration PPO diagnostics with and without the clamp defect.

The first PPO minibatch of the first iteration must report `approx_kl = 0` and
`clip_fraction = 0` exactly: the policy being scored is the policy that acted, so
the importance ratio is 1 by construction. This script measures what those two
diagnostics read on the real experiment config with the defect restored --
`Actor.act` returning the clamped action alongside the log-probability of the
unclamped draw -- and with the shipped fix in place.

It is here rather than derivable from `python -m src.algorithms.report` because it
requires re-introducing a bug, which no committed training run can do.
`tests/test_mappo.py::test_the_first_minibatch_of_the_first_iteration_cannot_have_moved`
is the guard; this is the magnitude.

One iteration only: collect `episodes_per_iteration` episodes, run the update, and
read the per-minibatch metrics in order. No baselines are evaluated, so the
rollout is the one the update actually consumed.

Run with ``python -m scripts.f10_first_minibatch``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor

from src.agents.actor_critic import ACTION_HIGH, ACTION_LOW, Actor
from src.algorithms.mappo import MAPPOTrainer, TrainerConfig
from src.envs.observation import PREDATOR

CONFIG = "configs/exp1_predators_vs_frozen_prey.yaml"


@contextmanager
def f10_restored() -> Iterator[None]:
    """Put the unfixed `Actor.act` back for the duration of the block."""

    @torch.no_grad()
    def broken_act(
        self: Actor, observations: Tensor, deterministic: bool = False
    ) -> tuple[Tensor, Tensor]:
        distribution = self.distribution(observations)
        raw = distribution.mean if deterministic else distribution.sample()
        # The defect, verbatim: the clamped action is returned, the raw draw's
        # log-probability is reported, and they describe different events.
        return (
            raw.clamp(ACTION_LOW, ACTION_HIGH),
            distribution.log_prob(raw).sum(dim=-1),
        )

    original = Actor.act
    Actor.act = broken_act
    try:
        yield
    finally:
        Actor.act = original


def first_iteration_minibatches(
    config_path: str, runs_root: str
) -> list[dict[str, float]]:
    """Return every minibatch's metrics from one real iteration, in order."""
    config = TrainerConfig.load(config_path)
    config.training.runs_root = runs_root
    trainer = MAPPOTrainer(config)
    runner = trainer.runners[PREDATOR]

    log: list[dict[str, float]] = []
    step = runner._minibatch_step

    def recording(
        batch: dict[str, Tensor], advantages: Tensor, rows: Tensor
    ) -> dict[str, float]:
        metrics = step(batch, advantages, rows)
        log.append({**metrics, "rows": float(rows.numel())})
        return metrics

    runner._minibatch_step = recording
    trainer._collect()
    runner.update()
    return log


def main(argv: list[str] | None = None) -> dict[str, list[dict[str, float]]]:
    """Print the F10-present / F10-fixed first-minibatch comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--runs-root", default="runs/_scratch_f10")
    args = parser.parse_args(argv)

    with f10_restored():
        present = first_iteration_minibatches(args.config, args.runs_root)
    fixed = first_iteration_minibatches(args.config, args.runs_root)

    def row(label: str, batches: list[dict[str, float]]) -> str:
        kl = sum(entry["approx_kl"] for entry in batches) / len(batches)
        clip = sum(entry["clip_fraction"] for entry in batches) / len(batches)
        rows = int(batches[0]["rows"])
        return f"{label:<44} {kl:>10.6f} {clip:>10.6f}   {rows:>5d} rows"

    total = len(present)
    print(f"one iteration of {args.config}, {total} minibatches")
    print(f"{'':<44} {'approx_kl':>10} {'clip_frac':>10}")
    print(row("F10 present  -- first minibatch", present[:1]))
    print(row(f"F10 present  -- mean of all {total}", present))
    print(row("F10 fixed    -- first minibatch", fixed[:1]))
    print(row(f"F10 fixed    -- mean of all {total}", fixed))
    return {"f10_present": present, "f10_fixed": fixed}


if __name__ == "__main__":
    main()
