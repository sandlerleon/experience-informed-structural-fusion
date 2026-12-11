# Pre-registration of the third phase: a public industrial benchmark (Tennessee Eastman process)

Written before any controller was run on the confirmatory data. Phases 1 and 2 (`PREREGISTRATION.md`, tag `freeze-1`;
`PREREGISTRATION_v2.md`, tag `freeze-2`), their code and results are unchanged. Frozen code and settings: git tag `freeze-3`.
The EI-SFP v2 controller (`eisf/experience2.py`) is used unchanged in its decision logic. Two things were added without
changing any v2 result:
- the measurement-noise scale and the noise-only tolerance may now be set per data set;
- a `monitor` baseline policy.

## Data
**Source.** Tennessee Eastman process, Braatz data set (Chiang, Russell & Braatz 2000), obtained from the public mirror
github.com/camaramm/tennessee-eastman-profBraatz. The licence is a University of Illinois/NCSA-style permission notice.
The data files are not redistributed in the repository; `data/tep/README.md` gives the download.
- `d00.dat`: normal operation, 500 samples at 3 min.
- `dXX.dat`: training runs with process fault IDV(XX), 480 samples, faulty throughout.
- `dXX_te.dat`: test runs, 960 samples, with the fault introduced at sample 160.

**Task (`eisf/tep.py`): an industrial soft sensor.**
- **Targets.** Two analyzer compositions: component E in the product (XMEAS 38, the analyzer result 10 samples later) and
  component C in the purge (XMEAS 31, 5 samples later).
- **Why these targets.** They were the analyzer variables best predicted by the 33 fast variables on the normal run (ridge
  R² 0.39 and 0.33 on the normal validation part). G and H in the product were tried first and were not predictable in
  normal operation (R² ≈ 0). This choice used the normal run only.
- **The three sources.**

| Source | What it is | Training | Cost |
|---|---|---|---|
| Surrogate ("act") | Ensemble of 5 structural-fusion networks on the 33 fast variables (XMEAS 1-22, XMV 1-11) | Normal training run, samples 0-399 | 0.01 |
| Verifier ("verify") | Dynamic ridge soft sensor on the fast variables at lags 0-5; penalty 300, chosen on the normal validation part; the stand-in for a nominal first-principles model | Same normal data | 1 |
| Measurement ("escalate") | The analyzer/laboratory value. As in phase 2, a measurement is always accompanied by a verifier run ("attributed check") | — | 20 + 1 |

- **Validation accuracy** (normal validation part, standardized units, mean absolute error): surrogate 0.647, verifier 0.603.
- **Sensor faults.** 6% of decisions; swap, stuck or offset (+0.4 standardized) of one fast variable. They affect both models;
  re-acquiring the observation costs 0.05.
- **Process monitors** for the `monitor` baselines, fitted on the normal training part:
  - PCA with 17 components (90% of variance), Hotelling T² and SPE, 99% limits from the validation part;
  - isolation forest (200 trees), 99% limit.

  Alarms are debounced: 3 consecutive alarms, then a burst of 10 checks, then at most one burst per 50 decisions.

## Frozen settings
**v2 settings.** All values in `DEFAULTS2` (frozen at `freeze-2`) are used unchanged, except the three that carry units. These
are rescaled by the ratio of measurement noise between this data set and the v2 benchmarks (0.2329 / 0.003):

| Setting | Value | Note |
|---|---|---|
| D0 | 4.6575 | |
| Df0 | 1.5525 | |
| sig_meas | 0.2329 | robust s.d. of successive analyzer updates in normal operation |
| tol0 | 0.5527 | noise-only tolerance, recomputed for two outputs as in v2 |

**Error prices.** κ ∈ {5, 10, 20}. In normal operation the soft-sensor error is about 0.65, so a check (cost 21) breaks even
at κ ≈ 32. All three prices are below that point, so "always check" is never trivially optimal in normal operation.

**Development** used only the normal run and the training fault runs: `experiments/v3_tep_streams.py dev`; the last 100
normal samples followed by each training fault run; sensor-fault seeds 0-2.
- It was run twice. The first run showed that the perception channels could never fire: p-values calibrated on 95
  validation samples cannot fall below 0.01. The reference set was therefore enlarged to the whole normal run, a plumbing
  fix made before freezing.
- No setting was tuned on the decision loss J.
- Development result (`results/v3_tep_dev.json`): mean J at κ = 5, 10, 20 was 8.09, 11.79 and 18.05 for EI-SFP v2. This
  compares with 10.39, 15.46 and 20.29 without ageing, and 9.45, 15.94 and 27.04 for the best monitor member.
- **Baseline families.** Their members are evaluated as families. The best member is chosen per κ on the confirmatory data,
  which favours the baselines.

## Confirmatory data (never run by any controller before the freeze)
- **Decision streams.** The 22 test runs `d00_te`-`d21_te` (decisions 0-949; process fault from decision 155), with
  sensor-fault seeds 70000 + 100·fault + seed and controller seeds 0-9.
- **Paired-history experiment.** Test runs as described in `experiments/v3_tep_causality.py`.

## Decision rule
- **Unit of analysis.** The process fault: the 21 faulty test runs, with J averaged over the 10 seeds of each fault.
- **Comparison.** "A beats B" if the mean paired difference J(A) − J(B) over the 21 faults is negative and the one-sided
  Wilcoxon signed-rank test gives p < 0.05.
- **Support.** Each hypothesis is evaluated at κ = 5, 10 and 20 and is supported only if every comparison holds; partial
  support is reported as a share.

| | Hypothesis | Comparison | Falsified if |
|---|---|---|---|
| H17 | Ageing experience transfers to the industrial benchmark | ei2 vs ei2_nohazard (no hazard, no evidence atom: familiarity-only reliability) | ei2 is not better at every κ |
| H18 | EI-SFP beats industrial process monitoring with the same actions and costs | ei2 vs the best of the monitor family (PCA T²/SPE and isolation forest, spot rates 0.01, 0.03 and 0.1); best member per κ | not better at every κ |
| H19 | Source attribution prevents unnecessary checks without costing decision quality | (a) normal test run d00_te: escalation share of ei2 below that of ei2_noattr; paired over the 10 seeds, the 95% t interval of the difference excludes 0. (b) Faulty runs: mean J of ei2 at most 5% above that of ei2_noattr | (a) or (b) fails at any κ |
| H20 | Verified experience causally changes decisions on industrial data | Paired histories (40 pairs, κ = 10): (a) B escalates more than A on identical probes; (b) after a full swap of learned states, A escalates more than B; (c) after deletion, A and B are each within 0.05 of a fresh machine's escalation share. Paired t, 95% | any of (a)-(c) fails |
| H21 | EI-SFP beats every baseline family | ei2 vs the best member of all baseline families: fixed policies, confidence gate with paid labels, recency kNN, local GP, BOCPD (3), ADWIN (3), periodic checks (6) and monitors (6); best member per κ | not better at every κ |

**Descriptive (no hypothesis):**
- per-fault results;
- ablations (no perception, fixed hazard);
- alarm rates of the monitors on faults that do not change the targets;
- delay to the first check after the fault;
- the share of re-acquisitions.
