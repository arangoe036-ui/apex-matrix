# Apex Matrix

**A 96-agent predator–prey testbed where both species learn simultaneously — MAPPO with a
centralized critic, sustaining ~770 decision-steps/sec with throughput that *rises* as the
population grows.** 48K LOC, 467 tests.

**Learning is real, and proven against a control verified inert.** Predators trained against frozen
prey go **7.441 → 13.921 mean return on 3 of 3 seeds**; a learning-rate-zero control goes
7.441 → 7.005 on **0 of 3**. That control is provably inert — policy entropy is bit-identical
across all 240 recorded rows, so it cannot have quietly learned anything.

With learning established, the testbed answers the question it was built for: **does cooperative
hunting emerge if you give a learner a reason to cooperate?** Ten separate mechanisms were built to
produce pack hunting, and each was measured against **its own** chance floor rather than against
zero. All ten failed — see **[RESULTS.md](RESULTS.md)**. Those ten controls are what make the
answer worth anything.

![Predators pursuing prey in the Apex Matrix arena](assets/apex-matrix-demo.gif)

*15 seconds of a trained run. Red darts are Predators, blue pentagons Prey — the shape carries heading,
so pursuit and flight read as direction rather than position. Green rings are health, with wounds
showing as a bright deficit arc; a second outer ring on a Prey is pregnancy, filling as gestation runs.
Green diamonds are food. Obstacles are drawn at both radii they enforce — the inner one a sight-line
stops at, the outer one a body collides with. The HUD tracks live population, deaths, unborn roster
slots, and elapsed biological time.*

---

## What it is

Four Predators and eight Prey live in a walled 2D arena. Each animal senses through 16 simulated
sight-lines, decides ten times a second, burns energy, and starves if it cannot eat. Predators eat by
striking; Prey eat by grazing food nodes that respawn on a timer. Both sides learn simultaneously
using MAPPO — each animal acts from its team's policy, graded by a centralized critic that can see the
whole arena.

Physics run at 30 Hz, decisions at 10 Hz, and the shipped episode is 200 decisions = 20 simulated
seconds. Animals can mate, gestate and give birth, so the population is a **state variable** rather
than a fixed roster.

| | |
|---|---|
| Environment | PettingZoo `ParallelEnv`, structure-of-arrays physics |
| Observation | 155 floats per agent · 16 raycasts, self state, neighbour density, identity |
| Action | 4 continuous channels — thrust, turn, sprint, strike |
| Algorithm | MAPPO — per-team actor, centralized critic over a 224-wide global state |
| Scale | 96 agents at ~770 decision-steps/sec, throughput *rising* with population |

## Headline results

- **Learning is real and proven against an inert control.** Predators trained against frozen Prey go
  7.441 → 13.921 mean return, 3 of 3 seeds; a learning-rate-zero control goes 7.441 → 7.005, 0 of 3.
  The control is provably inert — policy entropy bit-identical across all 240 recorded rows.
- **Ten coordination mechanisms, all falsified.** Proximity rewards, damage sharing, visible wounds,
  priced strikes, more time, speed asymmetry, hiding, readable teammate motion, undivided carcass
  credit, individual identity. No arm clears its own chance floor by a margin the seeds agree on.
- **More time made coordination measurably *worse*** — the only unanimous, spread-clearing movement
  on the coordination metric anywhere in the project, and it points the wrong way.
- **Identity produced division of labour without cooperation.** Slots differentiated in who pulls the
  trigger; no pack emerged.
- **The ecosystem does not sustain itself.** Population falls to 23–40% of its starting size on every
  seed of both reproduction arms. A second generation is reached; a third never is.
- **`1 SIMULATED YEAR: NO`** — 0 of 360 trained episodes reached the 4,884 decision steps a wolf-year
  needs. Predators go extinct before Prey in 338 of 360.

![Ten coordination mechanisms plotted against their own chance floors](assets/coordination-arms.png)

*Every arm against **its own** chance floor — what a uniform-random policy scores on the same held-out
layouts. This is why the negative result is trustworthy: an arm reading 1.067 looks like coordination
until the floor beside it reads 1.000, and one reading 1.027 looks like nothing until the floor beside
it reads 1.033 and the arm turns out to be* below *chance. Regenerate with
`python -m scripts.plot_coordination_arms`.*

Full evidence, controls, sample sizes and caveats in **[RESULTS.md](RESULTS.md)**.

## Install

```bash
git clone <this repo>
cd apex-matrix
pip install -r requirements.txt
pip install -e .
```

This installs a **CPU build of PyTorch**, which is portable and runs everything — training is just
slow. For the GPU environment the published figures were measured in, use `requirements-cuda.txt`
instead and read the comment at the top of it first: a bare `torch` pin silently installs a CPU wheel
and leaves a modern card completely idle.

Requires Python 3.10+. Runs on Windows, Linux and macOS; **Windows additionally runs one HUD-layout
test that needs the Consolas font**, which elsewhere skips with a stated reason. Saved frame renders
are byte-reproducible on a given machine but differ across platforms, because the HUD font comes from
the operating system — see [REPRODUCE.md](REPRODUCE.md) §5.

## Quickstart

```bash
# run the test suite (~100 s)
python -m pytest tests/ -q
python -m pytest tests/ -q -m "not perf"     # faster, skips throughput guards

# train from the shipped config
python -m src.algorithms.mappo --config configs/default.yaml

# watch a trained run live, with overlays and keyboard control
python -m scripts.watch runs/<run>/seed0 --stochastic

# dump PNG frames from a run without opening a window
python -m scripts.viewer_frames demo 900000 30
```

The live viewer supports pause (`space`), single-step (`.`), speed (`[` `]`), agent selection
(`tab`), and five overlay toggles on the number keys — strike arcs, sensor rays, targeting lines,
status bars and trails.

## What the viewer shows

Predators are oriented darts, Prey are pentagons, so heading and team read without relying on colour.
Each body carries a health ring with wounds as a bright deficit arc, stacked stamina / energy /
cooldown bars with the exhaustion threshold ticked, and — on a pregnant female — a gestation ring
that fills as the clock runs. Obstacles are drawn at both radii they enforce: the radius a sight-line
stops at, and the larger radius a body collides at. The HUD reports per-team population, deaths,
unborn roster slots, and elapsed **biological time**.

## Repository layout

```
src/envs/          environment, physics, observations, rewards, rendering
src/agents/        actor-critic networks
src/algorithms/    MAPPO trainer, rollout buffer, reporting
src/visualization/ run loading, viewer state, trail buffers
scripts/           experiment drivers, diagnostics, viewers
configs/           training configs; default.yaml is the shipped arena
tests/             467 tests, 2247 assertions
tests/fixtures/    committed checkpoints so the suite is self-sufficient
results/           measurement artifacts (JSON tallies, coordination ledger)
assets/            figures and the demo render
```

## Reproducing the results

`runs/` is not committed — the trained checkpoints are ~175 MB. Reproduction means retraining, and
**[REPRODUCE.md](REPRODUCE.md)** gives the exact commands, configs and expected outputs for each
experiment, plus what will and will not reproduce bit-for-bit.

The test suite is self-sufficient: a fresh clone with no `runs/` directory passes **459 tests with 8
skipped and 0 failures**. The eight skips are tests that assert across a whole arm × seed grid that is
too large to commit; they name the missing directories in their skip reason.

## Notes on reading the numbers

Three conventions are used throughout, and they are why the negative results are worth anything:

- **Event counts beside every ratio.** A rate with no denominator is not reported.
- **Per-seed values, always.** Three seeds do not support significance testing; direction agreement
  plus measured spread is the honest claim, and it is the one made.
- **Every mechanism was verified to have reached the learner before its result was read.** Nine of
  ten passed that check. The tenth failed it, and its conclusion is retracted in full rather than
  quietly dropped — see RESULTS.md §2.

## License

MIT. See [LICENSE](LICENSE).
