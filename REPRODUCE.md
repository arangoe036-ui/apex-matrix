# Reproducing the results

Everything in [RESULTS.md](RESULTS.md), and what it costs to get it back.

**Read this first: trained checkpoints are not in the repository.** `runs/` is ~175 MB and is
gitignored. Reproduction means **retraining**, not replaying. What *is* committed is enough to verify
the machinery end to end without training anything: 467 tests, and eleven real trained checkpoints
under `tests/fixtures/arms/` stored byte-for-byte.

---

## 1. Environment

```bash
git clone <this repo>
cd apex-matrix
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Python 3.10 or newer. The default `requirements.txt` installs a **CPU build of PyTorch** — portable,
correct, and slow.

### For the GPU environment the figures were measured in

```bash
pip install -r requirements-cuda.txt
```

The published numbers come from an **NVIDIA RTX 5080 (16 GB, sm_120)** on Windows 11 with Python 3.12
and `torch==2.13.0+cu130`.

**The trap that pinned file exists to prevent:** a bare `torch>=2.2.0` resolves to the default CPU
wheel. It installs cleanly, imports cleanly, reports no error, and leaves a modern card completely
idle. The failure mode is a silent ~100× slowdown, not a crash. If you have a different card, install
`requirements.txt` and then replace torch with the build matching your CUDA version from
[pytorch.org](https://pytorch.org).

Verify the GPU is actually being used before starting a long run:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Verify the install without training

```bash
python -m pytest tests/ -q
```

Measured, not estimated:

| environment | result |
|---|---|
| fresh clone, no `runs/`, **CUDA** | **459 passed, 8 skipped, 0 failed** |
| fresh clone, no `runs/`, **CPU-only** | **459 passed, 8 skipped, 0 failed** |
| full `runs/` grid present, either device | **467 passed, 0 skipped, 0 failed** |

**The suite does not require a GPU.** A CPU-only clone gives byte-identical pass/skip counts to a CUDA
one, so you can verify the whole build before deciding whether to spend GPU time on training.

Counts above are from Windows. **On Linux and macOS expect one additional skip** — the HUD font is
resolved from the operating system and one test needs a monospace face to enumerate states exactly.
See §5. Run with `-rs` to print the reason for every skip.

The 8 skips are tests that assert across a whole arm × seed grid — three seeds of both reproduction
arms, or all three seeds of one strike-price level — which no single committed fixture can satisfy.
Those seven run directories total 12.4 MB and are deliberately not committed. Each skip names the
directories it needs.

`-m "not perf"` deselects the four throughput guards for a faster run. `-m arms` selects only the
grid-dependent tests, which exit 0 by skipping on a clone.

## 3. Reproducing each result

All training goes through one entry point. `configs/default.yaml` is the shipped arena and **has not
been modified since the metabolism work** — every experiment below runs from a generated scratch
config instead, which is why the shipped one can be trusted as a fixed reference point.

```bash
python -m src.algorithms.mappo --config configs/<name>.yaml
```

Each run writes `checkpoint.pt`, `summary.json`, `metrics.csv` and `eval.csv` into
`runs/<name>/seed<n>/`.

### §1 — Learning against an inert control

Three configs, three seeds each:

```bash
python -m src.algorithms.mappo --config configs/exp1_predators_vs_frozen_prey.yaml
python -m src.algorithms.mappo --config configs/exp2_prey_vs_frozen_predators.yaml
python -m src.algorithms.mappo --config configs/exp3_degenerate_control.yaml
```

`exp3` is the `lr = 0` control. Check it is genuinely inert rather than merely flat: policy entropy
should be bit-identical across every recorded row and the PPO clip fraction exactly 0.

```bash
python -m scripts.reward_decomposition runs/exp1_predators_vs_frozen_prey
```

### §2 — The ten coordination mechanisms

Each mechanism has a driver under `scripts/` that runs the arm against its own control and prints the
table with event counts beside every ratio:

```bash
python -m scripts.m3d_cost_sweep          # priced swing, plus the control check
python -m scripts.m4_time_report          # more time  (§3, the worse-with-time result)
python -m scripts.m5_hare_report          # chase asymmetry and hiding
python -m scripts.m6_intent_report        # readable teammate motion
python -m scripts.m7_carcass_report       # undivided carcass credit
python -m scripts.m8_identity_report      # individual identity  (§3, differentiation)
```

**The chance floor is not optional.** Every arm's discriminator must be read against the value a
uniform-random policy produces on the same layouts, which each driver computes alongside the trained
figure. A `killers/kill` of 1.07 means nothing without the 1.033 beside it.

`scripts/proximity_counterfactual.py` reproduces mechanism 1's null result, and
`scripts/m3c_diagnosis.py` reproduces the perception measurement that voided mechanism 2 — the one
showing a Prey at 1 health changes zero bits of every Predator's observation.

#### The figure

```bash
pip install -e ".[viz]"
python -m scripts.plot_coordination_arms
```

Renders `assets/coordination-arms.png` from `results/coordination_arms.json`, the committed ledger of
all ten arms. The ledger is transcribed from the measurement runs rather than regenerated by them, so
it is a record, not an output — regenerate the underlying numbers with the drivers above and diff
against it. matplotlib is an optional extra on purpose: nothing in `src/` or `tests/` imports it.

### §4 — Reproduction and the biological year

```bash
python -m scripts.m9_stage_report                  # the two reproduction arms
python -m scripts.m9_pregnancy_predation           # pregnancy and predation, writes results/
python -m scripts.c1_stage_c                       # generations, 400 steps, halved metabolism
python -m scripts.c1_population_probe              # ecosystem tallies
python -m scripts.c2_biological_year               # the 1-simulated-year verdict. No training.
```

`c2_biological_year` replays twelve existing checkpoints with the episode cap set to one biological
year on the wolf anchor. It trains nothing, so it is the cheapest way to see the headline result — but
it needs the checkpoints, so run `c1_stage_c` first.

These four scripts write JSON tallies into `results/`. The committed copies are the published ones;
re-running overwrites them, so diff rather than assume.

### §6 — Throughput

```bash
python -m scripts.bare_env_throughput
python -m scripts.arena_sweep
```

**State your measurement window with any number you quote.** The same question returns 770, 938 or
~620–740 decision-steps/sec at 96 agents depending on where the window sits and how many animals are
still alive inside it. The canonical figure is a 400-step window from reset. Trial spread is ±15%.

### §7 — The observation divergence

```bash
python -m scripts.obs_parity_distribution
```

Runs the reference and batched observation paths against each other over millions of beam-agent
comparisons. **Thread configuration affects the result**, so freeze it across any arms you intend to
compare.

## 4. Watching it run

```bash
# live, interactive
python -m scripts.watch runs/<run>/seed0 --stochastic

# offscreen PNG frames, no window needed
python -m scripts.viewer_frames demo 900000 30
```

Use `--stochastic`. Deterministic action selection can freeze an untrained team into standing still.

The frame dumper is seeded on both the arena layout and torch's sampler, so the same command produces
byte-identical PNGs every time. It prints the seed beside the frame count so a set of frames names the
command that made it.

## 5. What will and will not reproduce exactly

**Will reproduce bit-for-bit, on every platform:**
- The committed fixture checkpoints — `tests/test_fixtures.py` asserts each against its recorded md5,
  and `.gitattributes` disables line-ending conversion on those paths specifically so the hashes hold
  on Linux and macOS as well as Windows.
- Every environment, physics, observation, reward and training test.

**Reproduces bit-for-bit on the same machine, but is platform-dependent:**
- **Frame renders from `scripts/viewer_frames` at a given seed.** Two runs of the same command on one
  machine produce byte-identical PNGs — that property is asserted by
  `test_two_demo_runs_at_the_same_seed_produce_identical_frames`. Across platforms they will differ,
  because the HUD font is resolved from the operating system (`SysFont("consolas")`). Windows ships
  Consolas; Linux and macOS generally do not, and pygame silently substitutes its own proportional
  default. Every glyph then lands on a different pixel.
- **One test, `test_the_census_line_fits_at_every_reachable_state`.** It enumerates every reachable
  population state exactly by maximising each team's field group independently, which is exact only
  under a constant advance width. Off Windows it **skips**, with the resolved advance widths printed in
  the skip reason. It does not fail, and nothing it guards is left unguarded — the HUD width assertions
  it sits beside measure whatever font is actually drawn, so they hold on every platform.

**Layout itself is not Windows-only.** Every HUD line is measured in the font it is really rendered
with, so the fit guarantees hold under the substituted face too. What is Windows-only is the *exhaustive*
form of one test and the exact pixels of a saved frame.

**Will not reproduce exactly:**
- **Training runs.** CUDA kernel nondeterminism, thread scheduling and driver version all move the
  weights. Direction and magnitude reproduce; the digits do not.
- **Any figure quoted to four decimal places from a training run.** Treat those as the values measured
  on that specific hardware, which is why per-seed spread is reported everywhere rather than a single
  pooled number.
- The evaluation-time RNG state of the reproduction replay, which cannot be reconstructed.

**Three seeds is not a sample size.** Nothing here is significance-tested and nothing should be.
Direction agreement across seeds plus measured spread is the claim being made — if you reproduce this
work and get the same directions with different digits, that is a successful reproduction.

## 6. Cost

Rough, on the RTX 5080:

| what | cost |
|---|---|
| full test suite | ~100 s |
| one training run, one seed, shipped config | tens of minutes |
| a three-seed experiment arm | a few hours |
| the full ten-mechanism grid | days of GPU time |
| `c2_biological_year` (replay only, no training) | minutes |

If you want the headline results without a GPU budget, run the test suite and then
`scripts/c2_biological_year.py` against the committed fixtures. That exercises the environment, the
loader, the metabolism clock and the biological-time conversion without training anything.
