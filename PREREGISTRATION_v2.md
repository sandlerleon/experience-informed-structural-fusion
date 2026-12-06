# Pre-registration of the second, prospective phase (EI-SFP v2)

Written before any v2 confirmatory run. The v1 pre-registration (`PREREGISTRATION.md`, tag `freeze-1`), its code and its
results are unchanged; v2 is a new phase, not a re-analysis. Frozen code and settings: git tag `freeze-2`.

## What is new in v2 (code: `eisf/experience2.py`)
1. Source-attributed surprise: after a measurement the simulator is also run (an "attributed check", cost c_esc + 1).
   Surrogate discrepancy (|g + d_int - y_sim|) updates an internal-competence memory that does not age; the corrected
   physics residual |y_obs - (y_sim + d_phys)|, compared with a calibrated tolerance TOL0 + tol_k * s_phys (TOL0 = 1.5 x
   95% quantile of the noise-only residual), is the only evidence of a change of the world, and it counts only when the
   observation was structurally consistent (context-channel p-value >= alpha, or re-acquired).
2. Hazard-integrated reliability: R_t = max_j k(z_t, z_j) exp(-(Lambda_t - Lambda_tau_j)), with cumulative hazard
   Lambda = sum of a statistical hazard estimate (events / exposure with a Gamma(a, b) prior and exponential forgetting
   rho = 0.97) plus an evidence atom -log(1 - q) at each attributed physics surprise.
3. Memory dispersion shrunk toward the measurement-noise variance (floor), split internal / physics memories.
4. Optional orientation and composition perception channels (heat only; combined with the context channel by Bonferroni).
5. Retention strategies for the experience memory (FIFO, random, diversity, utility).

## Development and frozen settings
Development data: heat streams, seeds 0-2, v1 change mechanisms only (the same development data as v1). Two grids were
run (`experiments/v2_tune_dev.py`; round 1 without, round 2 with the evidence atom; `results/v2_tune_dev_round1.json`,
`results/v2_tune_dev.json`); selection by mean relative regret to the hindsight selector at kappa = 300, 1000, 3000.
Selected (round 2, 36 points, mean relative regret 0.132; v1 EI on the same streams 0.159; runner-up 0.139):
hazard prior a = 0.05, b = 250 (prior mean 1/5000), tolerance multiplier tol_k = 1.0, spot-check rate eps = 0.02,
evidence atom q = 0.8. Round 1 (without the evidence atom) did not beat v1 EI (best regret 0.231): the integrated hazard
alone reacts too slowly when the hazard is learned, which is why the evidence atom was added before round 2.
Baseline implementations were checked for correct functioning on one development stream (heat, seed 0): the change
detectors initially never raised an alarm (BOCPD alarm rule, ADWIN range-based bound) and the deployment records diluted
their post-alarm memory; these were corrected before the freeze, without tuning on J. Everything else is as written in `DEFAULTS2`. Baseline hyperparameters were not tuned;
baseline families are evaluated as families and their best member is chosen on the confirmatory data (generous).

## Confirmatory data (never run by any controller before the freeze)
* heat, seeds 200-209, v2 mechanisms (v1 mechanisms plus a NEW one: a displaced heat source);
* Burgers, seeds 200-209, v2 mechanisms (plus a NEW one: linear damping);
* reaction-diffusion (Fisher-KPP with linear loss; new system, its surrogate ensemble is trained only after the freeze
  with unchanged code), seeds 200-209;
* four scenarios each, 2,000 decisions per stream, 6% sensor faults whose effect on the simulator is computed by direct
  numerical data assimilation (optimal-interpolation increment of the faulty readings, simulator re-run);
* paired-history experiment: heat seeds 300-309 (v2 mechanisms); E1 non-inferiority: training seeds 10-14.

## Decision rule
As in v1: "A beats B" if the mean over the 10 seeds of the paired difference J(A) - J(B) is negative and its 95% t
interval excludes zero; J = mean over episodes of (compute cost + kappa x absolute error). Unless stated, each hypothesis
is evaluated at kappa = 300, 1000, 3000 in every scenario on every system and is supported only if every comparison
holds; partial support is reported as a share.

| | Hypothesis | Comparison | Falsified if |
|---|---|---|---|
| H8 | Source attribution of surprise improves decisions | ei2 vs ei2_noattr (surprise measured against the surrogate answer), all scenarios, 3 systems | ei2 is not better |
| H9 | A statistical hazard estimate improves on fixed and surprise-rate ageing | ei2 vs ei2_fixed (lambda = 1/400) and vs ei2_rate (v1 EWMA rule), all scenarios, 3 systems | not better than either |
| H10 | v2 improves on v1 | ei2 vs ei (v1, frozen), all scenarios, 3 systems | not better |
| H11 | v2 beats stronger baselines given the same actions and costs | ei2 vs the best of: confidence gate with paid ground truth, recency-weighted kNN memory, local spatio-temporal GP (4-member family), Bayesian online change-point detection (3 spot rates), ADWIN (3), periodic checks (v2: 6 periods; v1: 4), Page-Hinkley (3), the fixed policies; best member per (scenario, kappa) chosen on the confirmatory data; all scenarios, 3 systems | any baseline is as good or better |
| H12 | The predicted error of acting is calibrated | ei2 traces at kappa = 1000: deciles of the predicted act error E_act vs realized act error, pooled over seeds and scenarios per system | Spearman rho between predicted and realized decile means < 0.8, or least-squares slope of realized on predicted decile means outside [0.5, 2] |
| H13 | Utility-based retention beats FIFO at limited capacity | heat: ret_utility vs ret_fifo at capacity 100 and 200, drifting scenarios | not better |
| H14 | Verified experience causally changes decisions | paired-history experiment (10 seeds): (a) on identical probes B escalates more than A; (b) a full experience swap reverses the difference; (c) deleting experience moves both to within 0.05 of the fresh machine's escalation share; paired t, 95% | any of (a)-(c) fails |
| H15 | Further structural channels improve perception | heat: ei2_cmb (context + orientation + composition) vs ei2 (context only), all scenarios | not better |
| H16 | One-pass fusion is non-inferior to the matched network | E1 at 16 sensors, 5 new seeds: one-sided 95% upper bound of the mean MAE ratio SFP / MLP-wide below 1.05 | upper bound >= 1.05 |

Descriptive (no hypothesis): ablations (no evidence atom, no hazard, no floor, no perception), random and diversity
retention, AUROC of all channels, scaling of wall-clock cost with grid resolution (31-255), and the v1 results re-run
with directly assimilated simulator answers. Negative results will be reported as such.
