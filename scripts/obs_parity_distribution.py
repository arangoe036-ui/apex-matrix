"""Measure batched-vs-reference observation parity as a distribution, per block.

This exists because ``test_batched_observations_match_the_reference_implementation``
asserted ``atol=1e-5`` at a scale where the real error was smaller than that, and the
question was then closed on a **single** measurement at 96 agents (5.245e-06) -- one
draw from this distribution, presented as a bound. This script produces the
distribution instead, so a tolerance can be set from measured data.

Three quantities are reported, and they are different in kind:

* **Continuous deviation, per block.** Self-state, ray distance and density are
  float arithmetic reordered for vectorization, so they disagree in low bits. This
  is the only part a tolerance can legitimately cover, and it is reported per
  block because the blocks differ by orders of magnitude.
* **Categorical disagreement.** The ray *type* one-hot is exactly 0.0 or 1.0, so a
  deviation of 1.0 means the two paths resolved different geometry on that beam.
  No tolerance is a correct answer to that.
* **The cause of each categorical case**, classified. Two mechanisms produce it,
  and only one of them is tangency:

  - ``tangency``: the discriminant straddles zero and the two paths take opposite
    branches on the "is the beam line clear of the circle" test.
  - ``range boundary``: the discriminants **agree**, and the near root lands within
    an ulp of ``MAX_RAY_RANGE``, on opposite sides of the range cutoff.

Both are downstream of one root cause, which is upstream of either predicate: the
beam direction vectors themselves differ by one ulp between the paths.
``cast_rays`` takes the float64 cosine and rounds it, then applies the rotation as
a 2x2 ``matmul``; ``_batch_raycast`` evaluates the cosine on a float32 array and
applies the rotation componentwise. Either 1-ulp difference is enough to move a
near root across a predicate boundary, so unifying either predicate alone does not
buy categorical agreement.

Run: ``python -m scripts.obs_parity_distribution 40 20``
"""

import sys

import numpy as np

from src.envs.core_env import ACTION_DIM, ApexMatrixEnv
from src.envs.observation import (
    _BEAM_LOCAL,
    DENSITY_DIM,
    MAX_RAY_RANGE,
    NUM_BEAMS,
    NUM_ENTITY_TYPES,
    RAYCAST_DIM,
    SELF_STATE_DIM,
    beam_directions,
    build_observation,
    build_observations,
    collect_occluders,
)

ROSTERS = {"12 agents": (4, 8), "96 agents": (32, 64)}
# Block boundaries in the 136-wide vector.
SELF = slice(0, SELF_STATE_DIM)
RAY_DIST = slice(SELF_STATE_DIM, SELF_STATE_DIM + NUM_BEAMS)
RAY_TYPE = slice(SELF_STATE_DIM + NUM_BEAMS, SELF_STATE_DIM + RAYCAST_DIM)
DENSITY = slice(
    SELF_STATE_DIM + RAYCAST_DIM, SELF_STATE_DIM + RAYCAST_DIM + DENSITY_DIM
)


def classify(world, agent_id, beam):
    """Return why the two paths resolve ``beam`` differently for ``agent_id``.

    Recomputes both discriminants for the offending beam. If they agree in sign the
    disagreement is not a tangency -- it is the ``MAX_RAY_RANGE`` cutoff.
    """
    row = world.agent_index[agent_id]
    occluders = collect_occluders(world)
    origin = world.positions[row].astype(np.float32)
    orientation = world.orientations[row]
    offsets = occluders.centers - origin
    centre_sq = np.einsum("md,md->m", offsets, offsets)
    chord_offset = occluders.radii**2 - centre_sq

    reference_projection = (beam_directions(float(orientation)) @ offsets.T)[beam]
    reference_disc = chord_offset + reference_projection**2

    half = NUM_BEAMS // 2
    cos_theta = np.cos(world.orientations[[row]])[:, None]
    sin_theta = np.sin(world.orientations[[row]])[:, None]
    beam_x = _BEAM_LOCAL[:half, 0][None, :]
    beam_y = _BEAM_LOCAL[:half, 1][None, :]
    directions = np.stack(
        [
            beam_x * cos_theta - beam_y * sin_theta,
            beam_x * sin_theta + beam_y * cos_theta,
        ],
        axis=2,
    )[0]
    batched_projection = (directions @ offsets.T)[beam % half]
    batched_disc = batched_projection * batched_projection + chord_offset

    signs_agree = (reference_disc >= 0.0) == (batched_disc >= 0.0)
    near = reference_projection - np.sqrt(np.maximum(reference_disc, 0.0))
    if (~signs_agree).any():
        return "tangency"
    if (np.abs(np.abs(near) - MAX_RAY_RANGE) < 1e-3).any():
        return "range boundary"
    return "unclassified"


def sweep(num_predators, num_prey, seeds, steps):
    """Return per-block deviation maxima and every categorical disagreement."""
    blocks = {"self": [], "ray dist": [], "density": []}
    mismatched_beams = []
    categorical = []
    for seed in range(seeds):
        env = ApexMatrixEnv(
            num_predators=num_predators, num_prey=num_prey, max_cycles=1000
        )
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for step in range(steps):
            env.step(
                {
                    agent: rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
                    for agent in env.agents
                }
            )
            if not env.agents:
                break
            batched = build_observations(env.world, env.agents)
            peak = dict.fromkeys(blocks, 0.0)
            mismatches = 0
            for agent in env.agents:
                reference = build_observation(agent, env.world)
                got = batched[agent]
                types = np.abs(
                    got[RAY_TYPE].reshape(NUM_BEAMS, NUM_ENTITY_TYPES)
                    - reference[RAY_TYPE].reshape(NUM_BEAMS, NUM_ENTITY_TYPES)
                ).max(axis=1)
                agreeing = types < 0.5
                mismatches += int((~agreeing).sum())
                for beam in np.flatnonzero(~agreeing):
                    categorical.append(
                        (seed, step, agent, int(beam), classify(env.world, agent, beam))
                    )
                for name, span in (("self", SELF), ("density", DENSITY)):
                    peak[name] = max(
                        peak[name], float(np.abs(got[span] - reference[span]).max())
                    )
                # Ray distance only on beams both paths resolved the same way. A
                # beam they disagree about is a categorical case, counted above, and
                # folding its 1.0-scale deviation into a tolerance would be the
                # dilution error this project has already made twice.
                if agreeing.any():
                    deviation = np.abs(got[RAY_DIST] - reference[RAY_DIST])[agreeing]
                    peak["ray dist"] = max(peak["ray dist"], float(deviation.max()))
            for name in blocks:
                blocks[name].append(peak[name])
            mismatched_beams.append(mismatches)
        env.close()
    return (
        {name: np.array(values) for name, values in blocks.items()},
        np.array(mismatched_beams),
        categorical,
    )


def report(label, peaks, mismatches, disagreements):
    """Print one roster's distribution and its categorical cases."""
    snapshots = mismatches.size
    print(f"--- {label} ---")
    print(f"snapshots {snapshots}")
    for name, values in peaks.items():
        over = int((values > 1e-5).sum())
        print(
            f"  {name:9s} max {values.max():.4e}  p99 "
            f"{np.percentile(values, 99):.4e}  p50 "
            f"{np.percentile(values, 50):.4e}  over 1e-5: {over} "
            f"({100.0 * over / snapshots:.1f}%)"
        )
    affected = int((mismatches > 0).sum())
    print(
        f"  ray type  snapshots with a categorically disagreeing beam: {affected} "
        f"({100.0 * affected / snapshots:.2f}%), worst "
        f"{int(mismatches.max())} beam(s) in one snapshot, "
        f"{int(mismatches.sum())} beam-agent cases in total"
    )
    causes = {}
    for *_, cause in disagreements:
        causes[cause] = causes.get(cause, 0) + 1
    print(f"  causes: {causes}")
    for seed, step, agent, beam, cause in disagreements[:10]:
        print(f"    seed {seed} step {step} {agent} beam {beam}: {cause}")


if __name__ == "__main__":
    seed_count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    step_count = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    # Optional third argument selects one roster, so the 96-agent tail can be
    # sampled deeply without paying for the 12-agent sweep as well.
    wanted = sys.argv[3] if len(sys.argv) > 3 else None
    for roster_label, (predator_count, prey_count) in ROSTERS.items():
        if wanted is not None and wanted not in roster_label:
            continue
        report(
            f"{roster_label}: {seed_count} seeds x up to {step_count} steps",
            *sweep(predator_count, prey_count, seed_count, step_count),
        )
