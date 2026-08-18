"""Measure the uniform-random capture and graze rate at each candidate arena size.

This is the measurement behind the `arena_size: 80.0` choice in
`configs/default.yaml` and the published arena table. It exists in the repository
because that table is not reproducible from
`python -m src.algorithms.report`, which only reads what a training run already
wrote: no training run sweeps the arena.

Uniform random actions on the held-out evaluation layouts (seed band 900000+),
the same layouts and the same count the graded runs use for their
`baseline_uniform_random` block, so the 80 m row here is directly comparable to
`runs/exp1_*/seed0/summary.json`.

Run with ``python -m scripts.arena_sweep``.
"""

from __future__ import annotations

import argparse

from src.algorithms.mappo import MAPPOTrainer, TrainerConfig, _aggregate

CONFIG = "configs/default.yaml"
ARENA_SIZES = (200.0, 120.0, 80.0)


def sweep(
    config_path: str, sizes: tuple[float, ...], episodes: int, runs_root: str
) -> list[dict[str, float]]:
    """Return one row of random-action statistics per arena size."""
    rows = []
    for size in sizes:
        config = TrainerConfig.load(config_path)
        config.env.arena_size = size
        config.training.runs_root = runs_root
        trainer = MAPPOTrainer(config)
        stats = _aggregate(trainer._evaluate_episodes(episodes, random_actions=True))
        rows.append({"arena": size, "cycles": config.env.max_cycles, **stats})
    return rows


def main(argv: list[str] | None = None) -> list[dict[str, float]]:
    """Print the sweep table in the form the published results quote it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument(
        "--runs-root",
        default="runs/_scratch_arena_sweep",
        help="Nothing is written; the trainer only needs a runs root to exist.",
    )
    args = parser.parse_args(argv)

    rows = sweep(args.config, ARENA_SIZES, args.episodes, args.runs_root)
    print(f"uniform random actions, {args.episodes} held-out layouts per size")
    for row in rows:
        print(
            f"arena {row['arena']:6.0f} cycles {row['cycles']:3.0f} | "
            f"caps/ep {row['captures']:5.2f} grazes/ep {row['grazes']:5.2f} "
            f"pred_ret {row['predator_return']:7.2f} "
            f"prey_ret {row['prey_return']:6.2f}"
        )
    return rows


if __name__ == "__main__":
    main()
