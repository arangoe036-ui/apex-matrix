"""Milestone 7's two arms, measured before Milestone 8.1 retires their checkpoints.

The generator of ``scripts/m8_frozen_m7.py``, and it is a separate script rather than a
mode of ``scripts/m8_identity_report.py`` for a reason that is specific to this
milestone: M8.1 widens the observation from 136 floats to 144, so the report cannot
exist until the identity channel does, and the numbers it compares against have to be
taken **before** that. There is exactly one ordering in which both are possible.

**What is lost, and why that is acceptable.** ``runs/m6_intent`` and
``runs/m7_carcass_lean`` are the two arms Milestone 8 is a one-variable comparison
against, and both are 136 wide. Adding the identity one-hot makes
``run_loader._check_widths`` refuse them by name, with no shim -- the same price
Milestone 3c and Milestone 6.1 paid, and for the same reason: a policy trained on a
136-wide observation has no valid meaning in a 144-wide arena, and zero-padding it into
one would produce plausible behaviour from a network fed a channel it never saw.

**What is NOT lost, and it is more than Milestone 6 kept.** A uniform-random policy
ignores the observation entirely, and ``build_env`` needs no weights, so each arm's
uniform-random control can still be re-measured at 144 after the width moves. That makes
the M8.6 cross-check three-way -- the frozen control at 136, the baseline arm's control
re-measured at 144, and the treatment arm's own control -- where Milestone 6 could only
manage two. See ``m8_identity_report.control_cross_check``.

Run: ``python -m scripts.m8_freeze`` at the Milestone 7 head, once and never again.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from pprint import pformat

import numpy as np
import torch

from scripts.m3d_cost_report import CONTROL_DRAWS
from scripts.m3d_cost_sweep import PARAMETERS, SEEDS, check_reference_arm
from scripts.m4_time_report import control_probes_by_draw
from scripts.tuning_report import add, probe_counts, read_level
from scripts.viewer_behaviour_probe import (
    ENCIRCLE_RADIUS,
    EVAL_SEEDS,
    SLOT_STATS,
    WIDE_SPREAD_DEG,
    build_env,
    slot_readings,
    uniform_encirclement_reference,
)
from src.envs import observation as obs
from src.visualization.run_loader import load_team_policies

INTENT = PARAMETERS["intent"]
CARCASS = PARAMETERS["carcass"]
# The two arms Milestone 8 compares against, and the only two the freeze needs.
# ``intent`` is the committed-default arena at 136 floats; ``carcass_lean`` is the same
# arena with undivided capture credit and the old energy arithmetic, which is the one
# rule measured to give a pair a real marginal advantage and therefore the pair where
# differentiation would have something to pay for.
BASELINES = (
    ("intent", INTENT, INTENT.levels[INTENT.default_index]),
    ("carcass_lean", CARCASS, (True, 0.0)),
)
FROZEN_MODULE = Path("scripts/m8_frozen_m7.py")
ENCIRCLEMENT = (
    "encircle spread deg",
    "share of pairs >90 deg",
    "encircled prey frac",
    "preds per encircled prey",
    "2+ preds alive frac",
    "encircle pairs",
)
JOINT = (
    "killers/kill (cyc)",
    "share of victims 2+",
    "multi-killer victims",
    "victims",
    "killers/kill (raw)",
)
CONTEXT = ("kills/200 steps", "pred speed m/s", "prey speed m/s", "pred-pred sep m")


def sensor_groups() -> dict[str, np.ndarray]:
    """Return the observation columns of the three ablations of known value.

    Milestone 6 established that an arm which trained with a channel the policy ignores
    has not tested it, and it established the units the answer is quoted in: blank a
    group of floats, put the *same* observation back through the *same* trained network,
    and take the mean absolute change in the deterministic action it commands. A number
    like 0.02 means nothing on its own and everything beside 0.20.

    These three are the yardstick rather than the question. ``distance`` is the eight
    neighbour distances a Predator has always chased on, ``health`` the eight health
    fields Milestone 3c added to make a wound visible, and ``motion`` the sixteen
    closing/crossing floats Milestone 6 added. Milestone 6 measured 0.060-0.073,
    0.171-0.199 and 0.060-0.082 for them; they are re-measured here on these arms so
    Milestone 8's identity reading sits beside figures taken in the same pass rather
    than beside quoted ones.
    """
    density = obs.SELF_STATE_DIM + obs.RAYCAST_DIM
    fields = density + obs.NEIGHBOR_FIELDS * np.arange(2 * obs.NEIGHBORS_PER_TEAM)
    return {
        "distance": fields,
        "health": fields + 2,
        "motion": np.concatenate([fields + 3, fields + 4]),
    }


def action_sensitivity(
    level: dict,
    groups: dict[str, np.ndarray],
    spreads: dict[str, tuple[np.ndarray, list[np.ndarray]]],
) -> dict[str, float]:
    """Step one arm's own policies through the held-out layouts and perturb what it saw.

    Two kinds of perturbation, and they answer two different questions:

    * ``groups`` -- columns blanked to zero. ``d|action| without X`` is how much of the
      network's behaviour rests on channel X, and it is the Milestone 6 reading.
    * ``spreads`` -- columns overwritten with each of several variants of the same
      block, the reading being the mean **pairwise** absolute action difference across
      those variants. This is Milestone 8.2's question exactly: feed one observation
      with different identity one-hots and measure how much the action moves. Blanking
      cannot answer it, because a network that reads the block only as "somebody is
      here" would move under blanking and not under relabelling.

    The arena is the arm's own, the actions that drive it are sampled as everywhere else
    in this project, and the measurement itself is deterministic -- otherwise the
    sampling noise would swamp the effect being measured.

    **The two accumulators are keyed by kind as well as by name**, because Milestone 8
    asks both questions about the *same* block: ``identity`` is a blanked group and a
    spread at once, and a dict keyed by name alone gave them one counter and printed
    their sum in both columns -- 0.2876 where the readings are 0.1748 and 0.1128. Caught
    the first time both were asked for, which is why the key is a pair now.
    """
    totals: dict[tuple[str, str], float] = {("blank", name): 0.0 for name in groups}
    totals.update({("spread", name): 0.0 for name in spreads})
    steps = 0
    for run in level["runs"]:
        policies = load_team_policies(run)
        torch.manual_seed(0)
        environment = build_env(run)
        for seed in EVAL_SEEDS:
            observations, _ = environment.reset(seed=seed)
            while environment.agents:
                live = set(environment.agents)
                actions: dict[str, np.ndarray] = {}
                for team, policy in policies.items():
                    subset = {
                        key: value
                        for key, value in observations.items()
                        if key in live and key.startswith(team)
                    }
                    actions.update(
                        policy.act_from_observations(subset, deterministic=False)
                    )
                hunters = {
                    key: value
                    for key, value in observations.items()
                    if key in live and key.startswith("predator")
                }
                if hunters:
                    _accumulate(policies["predator"], hunters, groups, spreads, totals)
                    steps += 1
                observations, _, _, _, _ = environment.step(actions)
        environment.close()
    reading = {
        f"d|action| without {name}": totals[("blank", name)] / max(steps, 1)
        for name in groups
    }
    reading.update(
        {
            f"d|action| across {name}": totals[("spread", name)] / max(steps, 1)
            for name in spreads
        }
    )
    reading["ablated steps"] = float(steps)
    return reading


def _accumulate(
    policy,
    observations: dict[str, np.ndarray],
    groups: dict[str, np.ndarray],
    spreads: dict[str, tuple[np.ndarray, list[np.ndarray]]],
    totals: dict[tuple[str, str], float],
) -> None:
    """Add this step's action sensitivity for every blanked group and every spread."""
    with torch.no_grad():
        base = policy.act_from_observations(observations, deterministic=True)
        for name, columns in groups.items():
            ablated = {}
            for agent_id, vector in observations.items():
                copy = vector.copy()
                copy[columns] = 0.0
                ablated[agent_id] = copy
            moved = policy.act_from_observations(ablated, deterministic=True)
            totals[("blank", name)] += float(
                np.mean(
                    [
                        np.abs(moved[agent_id] - base[agent_id]).mean()
                        for agent_id in observations
                    ]
                )
            )
        for name, (columns, variants) in spreads.items():
            drawn = []
            for variant in variants:
                relabelled = {}
                for agent_id, vector in observations.items():
                    copy = vector.copy()
                    copy[columns] = variant
                    relabelled[agent_id] = copy
                drawn.append(
                    policy.act_from_observations(relabelled, deterministic=True)
                )
            gaps = [
                np.abs(drawn[left][agent_id] - drawn[right][agent_id]).mean()
                for left in range(len(drawn))
                for right in range(left + 1, len(drawn))
                for agent_id in observations
            ]
            moved = float(np.mean(gaps)) if gaps else 0.0
            totals[("spread", name)] += moved


def read_arm(
    tag: str,
    parameter,
    values,
    spreads: dict | None = None,
    groups: dict | None = None,
) -> dict:
    """Measure one arm and attach its per-draw control, as Milestone 7 did.

    ``read_level`` already asserts that each run's own saved config records the level it
    is filed as, field by field, so a table built from a mislabelled directory fails
    here rather than three hours later.

    **The control is decomposed once and read three ways.** One pass of
    :func:`~scripts.m4_time_report.control_probes_by_draw` supplies the encirclement
    spread, the wide-share spread and -- the Milestone 8.6 remediation -- the per-slot
    readings of each draw on its own. The third is what makes the differentiation table
    comparable: an arm-seed's per-slot eta-squared is over 48 cells and the pooled
    control is over 240, whose nulls differ by 1.6x before any signal exists, so a
    48-cell arm reading is put beside 48-cell draws instead. Two of these came from two
    separate passes before and the values are unchanged, because both passes were the
    same five draws of the same twelve layouts computed twice.

    ``spreads`` and ``groups`` are passed straight to :func:`action_sensitivity`.
    ``spreads`` is empty at the freeze, where the channel it measures does not exist
    yet, and ``groups`` defaults to :func:`sensor_groups`; Milestone 8 adds the identity
    block to it so ``d|action| without identity`` is filled rather than printed as a
    column that can never be. They are parameters rather than a second pass because the
    pass is the expensive part: one rollout per seed with a forward pass per group, and
    running it twice to add one group would double the cost of the arm for nothing.
    """
    level = read_level(parameter, values, True)
    level["tag"] = tag
    level["values"] = list(values)
    probes = control_probes_by_draw(level)
    counts = [probe_counts(probe) for probe in probes]
    pooled = counts[0]
    for entry in counts[1:]:
        pooled = add(pooled, entry)
    for key, numerator, column in (
        ("control draws by encirclement", "encircle_spread_sum", "encircle spread deg"),
        ("control draws by wide share", "encircle_wide", "share of pairs >90 deg"),
    ):
        measured = pooled[numerator] / pooled["encircle_pairs"]
        assert abs(measured - level["behaviour control"][column]) < 1e-9, (
            "the per-draw control does not partition the pooled control on "
            f"{column!r}: {measured} against {level['behaviour control'][column]}"
        )
        level[key] = [entry[numerator] / entry["encircle_pairs"] for entry in counts]
    level["control slots by draw"] = [slot_readings(probe.slots) for probe in probes]
    check_slot_partition(level)
    level["sensitivity"] = action_sensitivity(
        level, groups or sensor_groups(), spreads or {}
    )
    return level


def check_slot_partition(level: dict) -> None:
    """Assert the per-draw slot readings partition the pooled control's cells.

    The same guard the ratio columns above get, on the quantity Milestone 8.3 is read
    off. ``slots control`` is one probe over all five draws and ``control slots by
    draw`` is the same episodes accumulated five ways, so every draw's cell count and
    role-pair count must sum to the pooled one exactly -- integers, hence ``==``. If
    they do not, the matched control is not the pooled control decomposed but a second
    measurement of it, and the per-seed comparison that rests on the sample sizes
    matching would be comparing an arm against draws of some other size.
    """
    for stat in SLOT_STATS:
        pooled = level["slots control"][stat]
        for column in ("cells", "role pairs"):
            summed = sum(draw[stat][column] for draw in level["control slots by draw"])
            assert summed == pooled[column], (
                "the per-draw control does not partition the pooled control on "
                f"{stat!r} {column!r}: {summed} against {pooled[column]}. The draws "
                "are collect_control's own five, so this is exact or the two are "
                "different measurements"
            )


def frozen_payload() -> dict:
    """Measure both Milestone 7 arms and return them with the provenance of the reading.

    Called once, at the Milestone 7 head, while the arms can still be loaded. Everything
    the Milestone 8 comparison needs has to be in here: the per-seed behavioural
    readings, the pooled ones, the uniform-random control on the same layouts, the
    per-draw control spread, the per-slot differentiation block, the channel-ablation
    yardstick and the ecosystem columns from each run's own ``summary.json``.
    """
    check_reference_arm()
    arms = {
        tag: read_arm(tag, parameter, values) for tag, parameter, values in BASELINES
    }
    return {
        # Provenance, and it is load-bearing rather than decorative: these figures are
        # comparable with a live arm only if the instrument is unchanged, and they are
        # unrepeatable only because the width is not.
        "observation width": obs.OBS_DIM,
        "fields per neighbour": obs.NEIGHBOR_FIELDS,
        "encircle radius": float(ENCIRCLE_RADIUS),
        "wide spread deg": float(WIDE_SPREAD_DEG),
        "eval layouts": len(list(EVAL_SEEDS)),
        "control draws": CONTROL_DRAWS,
        "seeds": list(SEEDS),
        "geometric null": uniform_encirclement_reference(
            f"{INTENT.run_dir(INTENT.levels[INTENT.default_index])}/seed{SEEDS[0]}"
        ),
        "arms": arms,
    }


FROZEN_HEADER = [
    '"""Milestone 7\'s two arms, measured before Milestone 8.1 retired their weights.',
    "",
    "GENERATED by ``python -m scripts.m8_freeze``. Do not edit by hand and do not",
    "regenerate: M8.1 widened the observation from 136 floats to 144 by adding an",
    "identity one-hot, so every checkpoint under ``runs/m6_intent`` and",
    "``runs/m7_carcass_lean`` is now refused by name by",
    "``run_loader._check_widths`` and the TRAINED half of these numbers cannot be",
    "produced again. They are the reference column of",
    "``scripts/m8_identity_report``.",
    "",
    "``observation width`` and ``fields per neighbour`` record the arena the figures",
    "were taken in, and the first of them is asserted against this build:",
    "``m8_identity_report.check_frozen`` requires the gap to be exactly the identity",
    "width, so a second widening cannot quietly reuse this column. The radius, the",
    "spread threshold, the layout count and the control draws record the instrument,",
    "so a later change to any of them is caught rather than silently comparing two",
    "different quantities under one name.",
    "",
    "The uniform-random control in here is the one half that IS reproducible at 144: a",
    "random policy reads no observation, and ``build_env`` needs no weights.",
    '"""',
    "",
]


def write_frozen(payload: dict) -> None:
    """Write the frozen payload as a Python module, then format it with black."""
    body = "\n".join(FROZEN_HEADER)
    body += "\n" + "FROZEN = " + pformat(payload, width=88, sort_dicts=True)
    body += "\n"
    FROZEN_MODULE.write_text(body, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "black", str(FROZEN_MODULE)], check=True)
    print(f"wrote {FROZEN_MODULE} at observation width {payload['observation width']}")


def main() -> int:
    """Measure both baselines at today's width and write the frozen module."""
    payload = frozen_payload()
    assert payload["observation width"] == obs.OBS_DIM
    for tag, level in payload["arms"].items():
        pooled = level["behaviour pooled"]
        victims = pooled["victims"]
        print(
            f"  {tag:>13}  {level['runs'][0]:<26} victims {victims:5.0f}  "
            f"killers/kill (cyc) {pooled['killers/kill (cyc)']:.4f}  "
            f"encirclement {pooled['encircle spread deg']:.4f}"
        )
    write_frozen(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
