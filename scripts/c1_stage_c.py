"""Stage C, question 1: does the population sustain across GENERATIONS?

Two arms, three seeds each, one field apart -- ``offspring_credit`` -- over a
**400 decision step** episode at **uniformly halved** metabolism. This module generates
the six configs, trains them, and prints the table.

**What "energy-matched" means here, and why it is the only lengthening that answers
Q1.** Reproduction is step-clocked (``gestation_steps``, ``mating_cooldown``,
``food_respawn_steps`` are counts of decisions) while metabolism is second-clocked. So
dividing every per-simulated-second rate by ``f`` and multiplying the episode by ``f``
leaves the metabolic *task* identical -- a moving agent still has to eat 90 energy past
its starting stock -- while giving reproduction ``f`` times as many steps to work in.
That asymmetry is the entire mechanism, and without it a second generation cannot fit:
a newborn holds ``newborn_energy`` 50 against a ``mating_energy`` of 60, so it must feed
at least once, then wait ``gestation_steps`` 40 for its own child to arrive.

**Uniform, not the M9 formula.** Scaling ``base_drain`` alone and leaving ``rest_regen``
fixed stretches the starvation clock faster than the episode, so the fraction of a
biological year an episode covers *falls* -- 4.1% to 2.5%. Uniform scaling is exactly
clock-neutral and pins it at 4.1%. Neither buys biological time, which is the point that
stands either way; uniform is the one that holds the energy economy's relative structure
intact. :func:`~src.envs.core_env.scale_metabolism` is the implementation and
``PER_SECOND_RATES`` is the enumeration that stops a rate being missed.

**The obvious list of rates to scale is INCOMPLETE and this module does not follow
it.** That list is five long: ``base_drain``, ``rest_regen``, ``move_drain``,
``sprint_drain``, ``starvation_health_drain``. ``health_regen`` is per simulated second
too, so leaving it out contradicts the rule the scaling is defined by -- every
per-second field enumerated and none missed. It is scaled here, 3.0 -> 1.5, and the
consequence is stated rather than buried: at the shipped rates one strike takes
65.0 / 3.0 = **21.7 s** to heal against a 20 s episode, so a wound outlasts the episode.
Left unscaled at 400 steps it would take 21.7 s against a 40 s episode and a wound would
become recoverable -- a change to the predation economy, arriving silently, on an arm
whose whole claim is that only the clock moved. Scaled, it is 43.3 s against 40 s and
the relation is preserved.

**No number here may be quoted against any Milestone 9 or earlier figure.**
C1 differs from the M9 arms in **two** fields -- episode length and the metabolic
scaling -- on top of the ``identity.visible: false`` those arms carry. C1a against
C1b is the only one-variable contrast here, and every count is a rate per live
agent-step because the episode is twice as long: a per-episode total is not comparable
across arms of different lengths, and M9 failed exactly that on ten of eleven columns.

Run: ``python -m scripts.c1_stage_c`` to train, ``--report`` to print the table from
runs already on disk.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

from scripts.m3d_cost_sweep import LOG_DIR, _train, write_override
from src.algorithms.mappo import TrainerConfig
from src.envs.core_env import (
    PER_EVENT_QUANTITIES,
    PER_SECOND_RATES,
    STEP_COUNTS,
    UNITLESS_FRACTIONS,
    MetabolismConfig,
    scale_metabolism,
    starvation_time,
)
from src.envs.observation import PREDATOR, PREY
from src.envs.rewards import OFFSPRING_REWARD

# The factor and the episode, and they are the same number by construction: the episode
# is multiplied by exactly what the metabolic clock is divided by, which is what makes
# the arm energy-matched rather than merely longer.
SCALE = 2.0
SHIPPED_STEPS = 200
EPISODE_STEPS = int(SHIPPED_STEPS * SCALE)

SEEDS = (0, 1, 2)
ITERATIONS = 80
CONFIG_DIR = Path("runs/stage_c_configs")
# The base of each arm is its Milestone 9 partner, so ``write_override``'s assertion
# reads "these seven fields and nothing else moved from m9_stage_a" -- which is the
# statement C1a's comparability rests on. ``offspring_credit`` is inherited from the
# base and is therefore never named here: it cannot be got wrong by this file.
ARMS = {
    "c1a_unpaid": Path("configs/m9_stage_a.yaml"),
    "c1b_paid": Path("configs/m9_stage_b.yaml"),
}


def scaled_fields() -> tuple[tuple[tuple[str, str], ...], tuple[float | int, ...]]:
    """Return the ``(block, field)`` pairs and values C1 moves, derived not transcribed.

    The metabolic half comes from :func:`~src.envs.core_env.scale_metabolism` applied to
    the **shipped** rates, so this function cannot disagree with the scaling the arena
    validates; the episode length is the one field outside the metabolism block.

    Deriving it rather than writing the seven numbers out is the point. A transcribed
    table is how ``health_regen`` went missing in the first place, and it would go
    missing here in exactly the same way.
    """
    shipped = MetabolismConfig()
    scaled = scale_metabolism(shipped, SCALE)
    moved = tuple(("metabolism", name) for name in PER_SECOND_RATES)
    values = tuple(getattr(scaled, name) for name in PER_SECOND_RATES)
    # An int, and it has to be: ``max_cycles`` reaches the rollout buffer's capacity as
    # ``episodes_per_iteration * (max_cycles + 1)``, and a float there is a shape
    # argument torch refuses. YAML round-trips 400.0 back as a float, so writing the
    # int is the only place this can be got right.
    return moved + (("env", "max_cycles"),), values + (EPISODE_STEPS,)


def write_arm(arm: str) -> Path:
    """Generate one arm's config from its Milestone 9 base and prove what moved.

    ``write_override`` asserts the whole :class:`TrainerConfig` -- all eight blocks --
    against the base with exactly these fields replaced, so a value landing in the wrong
    block or a key the loader ignores fails here rather than two hours later in a table.
    """
    moved, values = scaled_fields()
    return write_override(moved, values, CONFIG_DIR / f"{arm}.yaml", base=ARMS[arm])


def check_units_are_exhaustive() -> None:
    """Assert every field of :class:`MetabolismConfig` is classified by its unit.

    The enumeration has to be by name: *a missed rate is a silent second variable*.
    This is that requirement as an assertion rather than a reading: the four
    tuples must partition the dataclass exactly, so a field added later and left
    unclassified stops this run instead of defaulting into "not a rate" and quietly
    changing what a C1 arm is.
    """
    classified = (
        PER_SECOND_RATES + PER_EVENT_QUANTITIES + STEP_COUNTS + UNITLESS_FRACTIONS
    )
    declared = tuple(entry.name for entry in fields(MetabolismConfig))
    assert len(classified) == len(set(classified)), (
        "a metabolic field is classified under two units at once: "
        f"{sorted({name for name in classified if classified.count(name) > 1})}"
    )
    assert set(classified) == set(declared), (
        "the unit classification in src/envs/core_env.py does not cover "
        "MetabolismConfig exactly. Unclassified: "
        f"{sorted(set(declared) - set(classified))}; classified but not a field: "
        f"{sorted(set(classified) - set(declared))}. A per-second rate missing from "
        "PER_SECOND_RATES is a second variable that no table would report."
    )


def check_the_clock_stretched_by_exactly_the_factor() -> None:
    """Assert ``t_starve`` under C1 is exactly ``SCALE`` times the shipped one.

    The invariant that says the scaling is uniform rather than partial, computed from
    generated configs rather than from literals -- a literal would agree with a config
    that was never written. It is the clock-neutrality claim -- the starvation clock and
    the episode stretch by the same factor -- reduced to one equality.
    """
    shipped = TrainerConfig.load("configs/default.yaml").metabolism
    for arm in ARMS:
        made = TrainerConfig.load(write_arm(arm)).metabolism
        want = SCALE * starvation_time(shipped)
        got = starvation_time(made)
        assert abs(got - want) < 1e-9, (
            f"{arm}: t_starve is {got:.6f} s where uniform scaling by {SCALE} requires "
            f"exactly {want:.6f} s. The starvation clock and the episode must stretch "
            "by the same factor or the arm is not energy-matched -- it is a different "
            "metabolic difficulty wearing a longer episode."
        )
        # And the episode stretched with it, which is the other half of the equality.
        # ``is`` on the type as well as the value: 400.0 equals 400 and then fails in
        # the rollout buffer, where a float capacity is not a shape.
        steps = TrainerConfig.load(CONFIG_DIR / f"{arm}.yaml").env.max_cycles
        assert isinstance(steps, int) and steps == EPISODE_STEPS, (arm, repr(steps))


def check_the_arms_are_one_field_apart() -> None:
    """Assert C1a and C1b differ in ``offspring_credit`` and in nothing else.

    Inherited from the Milestone 9 bases rather than set here, so this checks that the
    inheritance survived generation -- which is the only way the one-variable contrast
    can be lost in this file.
    """
    a = TrainerConfig.load(CONFIG_DIR / "c1a_unpaid.yaml")
    b = TrainerConfig.load(CONFIG_DIR / "c1b_paid.yaml")
    for block in ("env", "metabolism", "ppo", "traits", "carcass", "identity"):
        assert getattr(a, block) == getattr(b, block), block
    moved = [
        entry.name
        for entry in fields(a.reproduction)
        if getattr(a.reproduction, entry.name) != getattr(b.reproduction, entry.name)
    ]
    assert moved == ["offspring_credit"], moved
    assert a.reproduction.offspring_credit is False
    assert b.reproduction.offspring_credit is True
    assert a.identity.visible is False and b.identity.visible is False


def train_all(iterations: int = ITERATIONS) -> None:
    """Train six arms, one subprocess each, printing the wall time of every one."""
    check_units_are_exhaustive()
    check_the_clock_stretched_by_exactly_the_factor()
    check_the_arms_are_one_field_apart()
    print(
        f"C1: {EPISODE_STEPS} decision steps at metabolism / {SCALE:g}. "
        f"t_starve {starvation_time(MetabolismConfig()):.3f} s -> "
        f"{starvation_time(scale_metabolism(MetabolismConfig(), SCALE)):.3f} s, "
        "asserted equal to the factor. Scaled rates: "
        + ", ".join(sorted(PER_SECOND_RATES))
    )
    started = time.perf_counter()
    for arm in ARMS:
        config = CONFIG_DIR / f"{arm}.yaml"
        for seed in SEEDS:
            wall = _train(
                config,
                arm,
                seed,
                iterations,
                LOG_DIR / f"{arm}_seed{seed}.log",
            )
            print(f"{arm} seed{seed}  {wall:8.1f} s", flush=True)
    print(f"six arms in {time.perf_counter() - started:.1f} s")


def summary(arm: str, seed: int) -> dict:
    """Return one run's ``summary.json``."""
    path = Path("runs") / arm / f"seed{seed}" / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def per_1k(value: float, phase: dict, team: str | None = None) -> float:
    """Return a per-episode mean as a rate per 1,000 live agent-steps.

    **The trap this comparison is most likely to fall into.** C1 runs 400 steps where
    M9 ran 200, so no per-episode total is comparable between them -- and
    within C1 the population changes inside an episode, so a per-episode total varies
    with how many agents existed to contribute to it. Every accumulating column below is
    divided by the live agent-steps that produced it.

    ``team`` picks that team's own denominator, which is what a per-team death count
    needs; everything arena-wide uses the total.
    """
    if team is not None:
        steps = float(phase[f"{team}_live_agent_steps"])
    else:
        steps = float(
            phase["predator_live_agent_steps"] + phase["prey_live_agent_steps"]
        )
    return 1000.0 * value * phase["episodes"] / steps if steps else float("nan")


def verdict(gaps: list[float], spread: float) -> str:
    """Return the direction three seeds carry, by this project's own convention."""
    if not (all(gap > 0 for gap in gaps) or all(gap < 0 for gap in gaps)):
        return "SEEDS DISAGREE"
    if max(abs(gap) for gap in gaps) <= spread:
        return "gap<=spread"
    return "UP on 3/3" if gaps[0] > 0 else "DOWN on 3/3"


# Column widths are fixed at DELIVERED scale rather than at whatever the first run
# happened to print. ``live agent-steps`` is the widest cell in the table -- a 400 step
# episode over a 24 row roster is up to 9,600 per episode and the summary sums 30 of
# them, so six digits are reachable and the header is 12 wide to hold one. A fence that
# fits toy counts and not real ones is how a print collision hides inside a passing test
# for a long time.
HEADER = (
    f"{'arm':10s} {'seed':4s} {'phase':6s} {'birth/1k':>9s} {'fail/1k':>8s} "
    f"{'gen2/1k':>8s} {'maxgenP':>8s} {'maxgenY':>8s} {'newborn':>8s} "
    f"{'pop_end':>8s} {'end/start':>10s} {'starvP/1k':>10s} {'starvY/1k':>10s} "
    f"{'caps/1k':>8s} {'graze/1k':>9s} {'agent-steps':>12s}"
)


def format_row(arm: str, seed: int, tag: str, p: dict, start: int) -> str:
    """Return one table line, so the fence in the tests can measure a REAL one.

    Separated from the printing for one reason: a print collision is invisible until two
    columns touch, and a test that formats its own row from toy numbers checks a width
    the delivered run never uses. This is the function that produces the shipped line,
    and ``test_the_c1_table_survives_a_delivered_scale_row`` feeds it the largest values
    a 400 step episode over a 24 row roster can produce.
    """
    rate = per_1k(p["predator_births"] + p["prey_births"], p)
    pop = p["predator_survivors"] + p["prey_survivors"]
    newborn = p["predator_newborn_survivors"] + p["prey_newborn_survivors"]
    second = p["predator_second_generation_births"] + p["prey_second_generation_births"]
    steps = p["predator_live_agent_steps"] + p["prey_live_agent_steps"]
    return (
        f"{arm:10s} {seed:<4d} {tag:6s} {rate:9.3f} "
        f"{per_1k(p['failed_births'], p):8.3f} "
        f"{per_1k(second, p):8.3f} "
        f"{p['predator_max_generation']:8.0f} "
        f"{p['prey_max_generation']:8.0f} "
        f"{newborn:8.3f} {pop:8.3f} {pop / start:10.3f} "
        f"{per_1k(p['predator_starvations'], p, PREDATOR):10.3f} "
        f"{per_1k(p['prey_starvations'], p, PREY):10.3f} "
        f"{per_1k(p['captures'], p):8.3f} "
        f"{per_1k(p['grazes'], p):9.3f} "
        f"{steps:12.0f}"
    )


TALLIES = Path("results/stage_c_c1_tallies.json")
# Columns a reward rule cannot reach. ``offspring_credit`` touches only the reward and a
# uniform-random policy cannot read a reward, so the two arms' controls must agree on
# every one of these to the last bit. Anything not here and not a return column is left
# out on purpose rather than by omission -- add one and say why.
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
    "refused_pregnant",
    "refused_energy",
    "refused_cooldown",
    "refused_taken",
    "ready_without_partner",
    "predator_births",
    "prey_births",
    "predator_max_generation",
    "prey_max_generation",
    "predator_second_generation_births",
    "prey_second_generation_births",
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


def check_the_controls_are_one_reward_apart(data: dict) -> int:
    """Assert the arms' uniform-random controls differ in the payout and nothing else.

    **Asserted, never printed.** In Milestone 7 this same guard printed in one
    direction where it should have raised, which is how a fake success gets published,
    and Milestone 9 ran the assertion form of it. This is that check at C1:

    * every behavioural column bit-identical between the arms, per seed -- a random
      policy cannot read a reward rule and ``offspring_credit`` touches only the
      reward, so births, deaths, generation depth, matings and both live agent-step
      counts must agree exactly;
    * and the RETURN columns must **differ**, by exactly ``OFFSPRING_REWARD * 2 *
      births / roster``. That is the stronger half: it says the rule fired, that it is
      paid to both parents, and that it changed nothing outside the payout. A control
      that reproduced the other arm's return exactly would mean the treatment never
      reached the arena and C1b is C1a.

    Returns:
        The number of column comparisons made, so the caller prints a size rather than
        asserting into silence.
    """
    arms = list(ARMS)
    compared = 0
    for seed in SEEDS:
        left = data[arms[0]][seed]["baseline_uniform_random"]
        right = data[arms[1]][seed]["baseline_uniform_random"]
        assert set(left) == set(right), seed
        for column in BEHAVIOURAL:
            assert left[column] == right[column], (
                f"seed{seed}: the two arms' uniform-random controls disagree on "
                f"{column!r} -- {left[column]} against {right[column]}. A random "
                "policy cannot read a reward rule and offspring_credit touches only "
                "the reward, so either the arms differ in something other than the "
                "payout, or the payout reached the arena."
            )
            compared += 1
        config = data[arms[0]][seed]["config"]
        rosters = {
            PREDATOR: config["env"]["num_predators"]
            + config["reproduction"]["extra_predator_slots"],
            PREY: config["env"]["num_prey"]
            + config["reproduction"]["extra_prey_slots"],
        }
        for team, roster in rosters.items():
            expected = OFFSPRING_REWARD * 2.0 * left[f"{team}_births"] / roster
            moved = right[f"{team}_return"] - left[f"{team}_return"]
            assert abs(moved - expected) < 1e-6, (
                f"seed{seed}: the {team} control's return moved by {moved} where the "
                f"credited births predict {expected} "
                f"({left[f'{team}_births']} births x 2 parents x {OFFSPRING_REWARD} "
                f"over a roster of {roster})."
            )
            assert moved > 0.0, (
                f"seed{seed}: the {team} control's return did not move, so "
                "offspring_credit never reached the arena and C1b is C1a"
            )
            compared += 1
    return compared


def write_tallies(data: dict) -> None:
    """Write every reported C1 cell to a committed JSON under ``results/``.

    ``runs/`` has never been in version control, so a figure that exists only there is
    uncheckable and one command from gone. Every reported Stage C number follows from
    this file by arithmetic, exactly as the Milestone 9 pregnancy tallies do, and the
    denominators are carried beside the counts so no rate has to be trusted.
    """
    payload = {
        "episode_steps": EPISODE_STEPS,
        "scale": SCALE,
        "iterations": ITERATIONS,
        "t_starve_shipped_s": starvation_time(MetabolismConfig()),
        "t_starve_c1_s": starvation_time(scale_metabolism(MetabolismConfig(), SCALE)),
        "scaled_rates": sorted(PER_SECOND_RATES),
        "arms": {
            arm: {
                str(seed): {
                    "config": data[arm][seed]["config"],
                    "wall_time_s": data[arm][seed]["wall_time_s"],
                    "env_steps": data[arm][seed]["env_steps"],
                    "peak_vram_bytes": data[arm][seed]["peak_vram_bytes"],
                    "final_eval": data[arm][seed]["final_eval"],
                    "baseline_uniform_random": data[arm][seed][
                        "baseline_uniform_random"
                    ],
                    "baseline_untrained_policy": data[arm][seed][
                        "baseline_untrained_policy"
                    ],
                }
                for seed in SEEDS
            }
            for arm in ARMS
        },
    }
    TALLIES.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\ntallies: {TALLIES}")


def report() -> int:
    """Print the per-seed C1 table and the one-variable contrast under it."""
    data = {arm: {seed: summary(arm, seed) for seed in SEEDS} for arm in ARMS}
    for arm in ARMS:
        for seed in SEEDS:
            config = data[arm][seed]["config"]
            assert config["env"]["max_cycles"] == EPISODE_STEPS, (arm, seed)
            assert config["identity"]["visible"] is False, (arm, seed)
            made = MetabolismConfig(**config["metabolism"])
            want = SCALE * starvation_time(MetabolismConfig())
            assert abs(starvation_time(made) - want) < 1e-9, (arm, seed)
    print(
        f"C1: {EPISODE_STEPS} steps at metabolism / {SCALE:g}; t_starve "
        f"{starvation_time(MetabolismConfig()):.3f} -> {want:.3f} s, asserted from "
        "each run's OWN recorded config, not from this file's constants."
    )
    print(
        "NOT COMPARABLE to any Milestone 9 or earlier number: two fields differ "
        "(episode length, metabolic scaling) on top of identity.visible: false. "
        "C1a against C1b is the only one-variable contrast here."
    )
    compared = check_the_controls_are_one_reward_apart(data)
    print(
        f"control cross-check: {compared} comparisons over {len(SEEDS)} seeds -- every "
        "behavioural column bit-identical between the arms, every return column moved "
        "by exactly the credited births. Asserted, not printed."
    )
    print()
    print(HEADER)
    print("-" * len(HEADER))
    births: dict[tuple[str, str], list[float]] = {}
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
                births.setdefault((arm, tag), []).append(
                    per_1k(p["predator_births"] + p["prey_births"], p)
                )
                print(format_row(arm, seed, tag, p, start))
    print()
    arms = list(ARMS)
    unpaid, paid = births[(arms[0], "train")], births[(arms[1], "train")]
    spread = max(unpaid) - min(unpaid)
    gaps = [b - a for a, b in zip(unpaid, paid)]
    print("C1b against C1a, paired by seed, births per 1,000 live agent-steps:")
    print(
        "  "
        + "  ".join(f"{gap:+.3f}" for gap in gaps)
        + f"   against C1a's own between-seed range of {spread:.3f}"
        + f"  ->  {verdict(gaps, spread)}"
    )
    control = [t - c for t, c in zip(unpaid, births[(arms[0], "rand")])]
    print("C1a against its own uniform-random control, which identifies the confound:")
    print("  " + "  ".join(f"{gap:+.3f}" for gap in control))
    print()
    depth = max(
        int(data[arm][seed]["final_eval"][f"{team}_max_generation"])
        for arm in ARMS
        for seed in SEEDS
        for team in (PREDATOR, PREY)
    )
    print(
        f"Q1 -- deepest generation reached by any C1 arm, seed or team: {depth}. "
        + (
            "A depth of 1 means every birth was to a member of the STARTING roster: "
            "babies were born, and the population did not replace itself."
            if depth <= 1
            else "A depth of 2 or more means an agent born during the episode became "
            "a parent during the same episode."
        )
    )
    write_tallies(data)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the command line parser."""
    parser = argparse.ArgumentParser(description="Stage C, Q1: generational depth.")
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print the table from runs already on disk instead of training.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=ITERATIONS,
        help="Iteration count per arm. The default is M9's and must not be cut to "
        "save wall time: that would change the training budget.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Generate and train the six arms, or print the table."""
    arguments = build_arg_parser().parse_args(argv)
    if arguments.report:
        return report()
    train_all(arguments.iterations)
    return report()


if __name__ == "__main__":
    sys.exit(main())
