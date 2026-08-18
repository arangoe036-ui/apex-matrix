"""Render the ten coordination mechanisms and their chance floors as one figure.

Ten mechanisms were built to make Predators hunt as a pack and all ten were
falsified. The result is easy to state and hard to see, because the interesting
quantity is not any arm's value but its distance from **its own** chance floor --
the value a uniform-random policy produces on the same held-out layouts. An arm
reading 1.067 looks like coordination until the floor beside it reads 1.000, and
an arm reading 1.027 looks like nothing until the floor beside it reads 1.033 and
the arm is revealed to be *below* chance.

So the figure plots the pair, never the value alone, and prints the victim count
against every ratio.

Four of the ten were not measured on this discriminator and are drawn as rows
without markers rather than left out: two because the mechanism was measured on
something else, one because its conclusion is withdrawn, and one because it is a
series across episode lengths rather than a single arm. Dropping them would make
the figure tidier and would misrepresent the work.

Reads ``results/coordination_arms.json``. Needs matplotlib::

    pip install -e ".[viz]"
    python -m scripts.plot_coordination_arms

Writes ``assets/coordination-arms.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DATA = Path("results/coordination_arms.json")
OUT = Path("assets/coordination-arms.png")

INK = "#1b1e24"
MUTED = "#8a9099"
FLOOR = "#9aa3ad"
TREATED = "#c8503f"
BELOW = "#7a4fa3"
RULE = "#d8dbe0"
PANEL = "#f7f8fa"


def load(path: Path) -> dict[str, Any]:
    """Return the arms ledger, failing loudly if it is not where it should be."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. It is committed alongside this script; run from "
            "the repository root."
        )
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _row_label(arm: dict[str, Any]) -> str:
    return f"{arm['mechanism']}. {arm['name']}"


def render(ledger: dict[str, Any], out: Path) -> Path:
    """Draw the figure and return the path written."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    arms = ledger["arms"]
    rows = len(arms)
    figure, axes = plt.subplots(figsize=(13.0, 0.66 * rows + 2.6))
    figure.patch.set_facecolor("white")
    axes.set_facecolor("white")

    measured = [a for a in arms if "treated" in a]
    values = [a["treated"] for a in measured] + [a["floor"] for a in measured]
    series = [p["value"] for a in arms if "series" in a for p in a["series"]]
    low, high = min(values + series), max(values + series)
    pad = (high - low) * 0.16
    left, right = low - pad, high + pad

    blended = matplotlib.transforms.blended_transform_factory(
        axes.transAxes, axes.transData
    )

    for index, arm in enumerate(arms):
        y = rows - index - 1
        if index % 2 == 0:
            axes.axhspan(y - 0.5, y + 0.5, color=PANEL, zorder=0, lw=0)

        if "treated" in arm:
            floor, treated = arm["floor"], arm["treated"]
            beat = treated > floor
            colour = TREATED if beat else BELOW
            axes.plot(
                [floor, treated], [y, y], color=colour, lw=2.0, alpha=0.5, zorder=2
            )
            axes.plot(floor, y, "|", color=FLOOR, ms=15, mew=2.6, zorder=3)
            axes.plot(
                treated,
                y,
                "o",
                color=colour,
                ms=9,
                zorder=4,
                markeredgecolor="white",
                markeredgewidth=1.2,
            )
            gap = treated - floor
            axes.text(
                1.025,
                y,
                f"{treated:<7.3f} vs {floor:<7.3f} " f"{gap:<+8.3f} n={arm['victims']}",
                transform=blended,
                va="center",
                ha="left",
                fontsize=8.6,
                color=INK if beat else BELOW,
                family="monospace",
                clip_on=False,
            )
        elif "series" in arm:
            points = arm["series"]
            xs = [p["value"] for p in points]
            axes.plot(xs, [y] * len(xs), color=MUTED, lw=1.4, alpha=0.6, zorder=2)
            for order, (x, point) in enumerate(zip(xs, points)):
                axes.plot(
                    x,
                    y,
                    "o",
                    ms=7 - order * 0.7,
                    color=BELOW,
                    zorder=4,
                    markeredgecolor="white",
                    markeredgewidth=1.0,
                )
            axes.annotate(
                "200 steps",
                (xs[0], y),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=7,
                color=MUTED,
            )
            axes.annotate(
                "600",
                (xs[-1], y),
                textcoords="offset points",
                xytext=(0, -13),
                ha="center",
                fontsize=7,
                color=MUTED,
            )
            axes.text(
                1.025,
                y,
                "1.0685 -> 1.0155 as the episode tripled",
                transform=blended,
                va="center",
                ha="left",
                fontsize=8.6,
                color=BELOW,
                family="monospace",
                clip_on=False,
            )
        else:
            axes.text(
                0.012,
                y,
                f"not measured on this axis  --  {arm['verdict']}",
                transform=blended,
                va="center",
                ha="left",
                fontsize=8.6,
                color=MUTED,
                style="italic",
                clip_on=False,
            )

    axes.set_yticks(range(rows))
    axes.set_yticklabels([_row_label(a) for a in reversed(arms)], fontsize=9.5)
    axes.set_ylim(-0.5, rows - 0.5)
    axes.set_xlim(left, right)
    axes.set_xlabel(
        "killers/kill (cyc) -- mean Predators damaging a victim within one strike "
        "cycle of its death",
        fontsize=9,
        color=INK,
    )
    axes.tick_params(axis="x", labelsize=8.5, colors=MUTED)
    axes.tick_params(axis="y", length=0)
    for edge in ("top", "right", "left"):
        axes.spines[edge].set_visible(False)
    axes.spines["bottom"].set_color(RULE)
    axes.grid(axis="x", color=RULE, lw=0.7, alpha=0.7, zorder=1)
    axes.set_axisbelow(True)

    figure.text(
        0.035,
        0.965,
        "Ten mechanisms built to produce pack hunting. All ten falsified.",
        fontsize=15,
        color=INK,
        va="top",
        ha="left",
        weight="bold",
    )
    figure.text(
        0.035,
        0.925,
        "Each arm against ITS OWN chance floor -- what a uniform-random policy "
        "scores on the same held-out layouts.\nNine of the ten were verified to "
        "have reached the learner before the result was read.",
        fontsize=9.2,
        color=MUTED,
        va="top",
        ha="left",
        linespacing=1.5,
    )

    axes.legend(
        handles=[
            Line2D(
                [],
                [],
                color=FLOOR,
                marker="|",
                ls="none",
                ms=13,
                mew=2.6,
                label="chance floor (uniform-random policy, same layouts)",
            ),
            Line2D(
                [],
                [],
                color=TREATED,
                marker="o",
                ls="none",
                ms=8,
                label="treated arm, above its floor",
            ),
            Line2D(
                [],
                [],
                color=BELOW,
                marker="o",
                ls="none",
                ms=8,
                label="treated arm, at or below its floor",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, -0.085),
        ncol=3,
        frameon=False,
        fontsize=8.6,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    figure.subplots_adjust(left=0.175, right=0.635, top=0.855, bottom=0.135)
    figure.savefig(out, dpi=200, facecolor="white")
    plt.close(figure)
    return out


def main(argv: list[str] | None = None) -> int:
    """Render the figure from the committed ledger."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    arguments = parser.parse_args(argv)

    ledger = load(arguments.data)
    written = render(ledger, arguments.out)
    measured = sum(1 for a in ledger["arms"] if "treated" in a)
    print(
        f"{written}  --  {len(ledger['arms'])} mechanisms, "
        f"{measured} on killers/kill (cyc), "
        f"{written.stat().st_size / 1e3:.0f} kB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
