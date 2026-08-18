"""Measure bare-environment throughput at the Milestone 2 population, no policy.

This is the harness behind one row of the published bare-environment table --
the 3-trial 2,355-2,596 steps/sec row, mean 2,514 -- and the source of the ~6-8%
figure for how much of raw environment throughput the trainer keeps. It is kept in
the repository because that table is a range whose rows are only meaningful with
their harness named: the three harnesses disagree by
about 10%, which is more than most optimizations anyone would attempt against it.
Deleting this file would delete the definition of one of its three rows.

The configuration is the graded runs' own: 4 Predators, 8 Prey, 6 obstacles,
12 food, 80 m arena, 200 cycles, as in `configs/default.yaml`. Scripted uniform
random actions are built up front and only live agents are passed to `step`, so
what is timed is environment work rather than harness bookkeeping.

Run with ``python -m scripts.bare_env_throughput``.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from src.agents.actor_critic import ACTION_DIM
from src.envs.core_env import ApexMatrixEnv

SEED = 0
WARMUP_STEPS = 100
TRAINER_RATES = (182, 202)


def measure(steps: int, trials: int) -> list[float]:
    """Return one decision-steps/sec reading per trial at the M2 population."""
    environment = ApexMatrixEnv(
        num_predators=4,
        num_prey=8,
        num_obstacles=6,
        num_food=12,
        max_cycles=200,
        arena_size=80.0,
    )
    environment.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    scripted = [
        {
            agent_id: rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
            for agent_id in environment.possible_agents
        }
        for _ in range(steps)
    ]

    def run(actions_sequence: list[dict]) -> int:
        taken = 0
        for actions in actions_sequence:
            live = {
                agent_id: action
                for agent_id, action in actions.items()
                if agent_id in environment.agents
            }
            environment.step(live)
            taken += 1
            if not environment.agents:
                environment.reset(seed=SEED)
        return taken

    run(scripted[:WARMUP_STEPS])

    rates = []
    for _ in range(trials):
        environment.reset(seed=SEED)
        start = time.perf_counter()
        taken = run(scripted)
        rates.append(taken / (time.perf_counter() - start))
    return rates


def main(argv: list[str] | None = None) -> list[float]:
    """Print the reading in the form the published table quotes it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args(argv)

    rates = measure(args.steps, args.trials)
    mean = sum(rates) / len(rates)
    print("bare env, 4 predators + 8 prey, 80 m, no policy:")
    print(
        f"  {', '.join(f'{rate:.0f}' for rate in rates)} steps/sec "
        f"({len(rates)} runs)"
    )
    print(f"  mean {mean:.0f} steps/sec")
    for trainer_rate in TRAINER_RATES:
        print(
            f"  trainer at {trainer_rate} steps/s keeps "
            f"{100 * trainer_rate / mean:.1f}% of it"
        )
    return rates


if __name__ == "__main__":
    main()
