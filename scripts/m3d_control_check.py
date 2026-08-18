"""Milestone 3d: prove the sweep's control arm is the Milestone 3c arena, exactly.

The ``strike_energy_cost = 0.0`` arm has to reproduce Milestone 3c *within seed
noise*, and it is checked first, because a control that does not reproduce means
something other than the price moved and the whole sweep is uninterpretable.

It reproduces on a stronger standard than that, and the stronger one is the point:
at zero price the affordability test is ``energy >= 0.0``, which every living row
satisfies because ``_update_physiology`` floors energy at zero, so the field is a
no-op rather than a small perturbation. **Every training iteration, every
evaluation episode and every weight must therefore be identical**, not merely
close -- and this compares them that way, so a difference of one part in 10^7 is a
failure here rather than something to be argued about.

Three artifacts, because each would miss a different regression:

* ``metrics.csv`` -- the training curve. ``wall_time_s`` is excluded and it is the
  only excluded column; it is a clock reading, not a result.
* ``eval.csv`` -- the per-episode baselines and the final paired evaluation.
* ``checkpoint.pt`` -- the weights themselves, tensor by tensor with
  ``torch.equal``, because two runs can produce the same logged means from
  different parameters. The saved ``config`` block differs by construction: it now
  records ``strike_energy_cost``, which is the field being added.

Run: ``python -m scripts.m3d_control_check``
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

CONTROL = "runs/m3d_cost_c000"
REFERENCE = "runs/m3c_sight"
SEEDS = (0, 1, 2)
# A clock reading, and the only column allowed to differ.
EXCLUDED = "wall_time_s"


def compare_csv(left: Path, right: Path) -> list[str]:
    """Return the columns whose values differ between two run CSVs."""
    with left.open(encoding="utf-8") as handle:
        rows_left = list(csv.DictReader(handle))
    with right.open(encoding="utf-8") as handle:
        rows_right = list(csv.DictReader(handle))
    if len(rows_left) != len(rows_right):
        return [f"row count {len(rows_left)} against {len(rows_right)}"]
    # The column sets first, and in both directions. Iterating the left header and
    # comparing values is a one-sided check: a column present only on the right
    # would never be looked at, and this function's whole output is the word
    # "identical".
    columns = set(rows_left[0]) ^ set(rows_right[0])
    if columns:
        return [f"columns {sorted(columns)} on one side only"]
    return [
        column
        for column in rows_left[0]
        if column != EXCLUDED
        and any(a[column] != b[column] for a, b in zip(rows_left, rows_right))
    ]


def compare_weights(left: Path, right: Path) -> list[str]:
    """Return the parameter names that are not bit-identical.

    The key sets are compared before the tensors, and in both directions, for the
    same reason as in :func:`compare_csv`: iterating the left checkpoint's teams and
    parameters makes an extra key on the right invisible, and "bit-identical" is a
    claim about the whole payload rather than about the subset one side happens to
    name.
    """
    payload_left = torch.load(left, map_location="cpu", weights_only=False)
    payload_right = torch.load(right, map_location="cpu", weights_only=False)
    teams = set(payload_left["teams"]) ^ set(payload_right["teams"])
    if teams:
        return [f"teams {sorted(teams)} on one side only"]
    differing = []
    for team, block in payload_left["teams"].items():
        other = payload_right["teams"][team]["policy"]
        unmatched = set(block["policy"]) ^ set(other)
        if unmatched:
            differing.append(f"{team}: parameters {sorted(unmatched)} on one side only")
            continue
        for name, tensor in block["policy"].items():
            if not torch.equal(tensor, other[name]):
                gap = float((tensor - other[name]).abs().max())
                differing.append(f"{team}.{name} (max |delta| {gap:.3e})")
    return differing


def main() -> int:
    """Compare every control seed against its Milestone 3c counterpart."""
    failures = 0
    for seed in SEEDS:
        control = Path(CONTROL) / f"seed{seed}"
        reference = Path(REFERENCE) / f"seed{seed}"
        print(f"seed{seed}: {control} against {reference}")
        for name in ("metrics.csv", "eval.csv"):
            differing = compare_csv(control / name, reference / name)
            status = "IDENTICAL" if not differing else f"DIFFERS: {differing}"
            failures += bool(differing)
            print(f"    {name:12s} {status}  (ignoring {EXCLUDED})")
        differing = compare_weights(
            control / "checkpoint.pt", reference / "checkpoint.pt"
        )
        failures += bool(differing)
        print(
            f"    {'weights':12s} "
            + ("BIT-IDENTICAL" if not differing else f"DIFFERS: {differing}")
        )
    print("\ncontrol reproduces Milestone 3c" if not failures else "\nCONTROL FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
