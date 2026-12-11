# Experience-Informed Structural Fusion Processing (EI-SFP)

Leon Sandler, Independent Researcher, sandler.leon@gmail.com, ORCID 0009-0007-4584-808X

This repository holds the code, pre-registration and results for the manuscript *"Memory-Grounded Structural Fusion for Detectability-Aware Adaptive Scientific Computing"* (first submitted title: "From Human Experience to Machine Intelligence"), prepared for **Machine Learning for Computational Science and Engineering** (Springer Nature).

## What it is

A fast learned surrogate answers each decision. A metacognitive controller then decides whether that answer can be trusted, or whether the system should do one of three things:

* **explore**: re-acquire the observation,
* **verify**: run a simulator with the nominal physics, or
* **escalate**: obtain the ground truth.

The decision rests on four sources of information:

1. **Structural perception channels.** A feature-rarity channel asks whether each value is typical. A contextual-consistency channel asks whether the values are arranged as usual.
2. **Episodic memory of verified outcomes.** Recollection is weighted by similarity and by the age of each verification.
3. **Reliability of experience.** This is `R = max_j k(z, z_j) exp(-lambda (t - tau_j))`. Without the age term it reduces to plain familiarity.
4. **Online change rate.** An estimate of how fast the environment changes, learned from the surprises found at verification.

All data are simulated: a 2-D heat-transfer system, 1-D viscous Burgers flow and (second phase) a 1-D reaction-diffusion system, each with hidden changes of the physics, unfamiliar inputs and sensor faults.

## Three pre-registered phases

| Phase | Freeze | Controller | Data | Results |
|---|---|---|---|---|
| 1 | tag `freeze-1`, `PREREGISTRATION.md` | EI-SFP v1 (`eisf/experience.py`) | heat + Burgers, seeds 100-109 | `results/confirm_*.json`, `results/hypotheses.json` |
| 2 | tag `freeze-2`, `PREREGISTRATION_v2.md` | EI-SFP v2 (`eisf/experience2.py`): source-attributed surprise (surrogate / simulator / sensors), split internal and physics memories, hazard-integrated reliability with evidence atoms, dispersion floor, retention strategies | heat + Burgers + reaction-diffusion, seeds 200-209, new hidden mechanisms, direct data assimilation of sensor faults; nine baseline families | `results/v2_*.json`, `results/hypotheses_v2.json` |
| 3 | tag `freeze-3`, `PREREGISTRATION_v3.md` | EI-SFP v2, unchanged logic (noise scale per data set) | public industrial benchmark: Tennessee Eastman process soft sensor (Braatz data, 21 process faults; data not redistributed, see `data/tep/README.md`); PCA T2/SPE and isolation-forest monitors added | `results/v3_tep_*.json`, `results/v3_summary.json` |

Second-phase decisions: H12 (calibration), H14 (paired-history causality) and H16 (fusion non-inferiority) supported; H8, H9, H10, H11, H13 and H15 not supported. The age discount is the decisive component on all three systems. A post hoc analysis shows that at error prices of 300 and above the v2 controller never acts on the surrogate (it allocates simulation and measurement), so the surrogate saves compute only at lower error prices.

## Layout

| Path | Content |
|---|---|
| `eisf/physics.py` | batched heat and Burgers solvers, input generators |
| `eisf/data.py` | training sets and decision streams (cached in `results/cache`, regenerated from seeds) |
| `eisf/autodiff.py` | minimal reverse-mode autodiff (checked against finite differences) |
| `eisf/models.py` | surrogates: structural fusion (SFP), MLP, attention fusion, iterative fold (SEQ), ridge |
| `eisf/perception.py` | feature and contextual channels, sensor faults, AUROC |
| `eisf/experience.py` | memory, reliability, change rate, controller, baselines, ablations |
| `eisf/pipeline.py` | surrogate ensembles, calibration, decision context |
| `eisf/analysis.py` | paired seed-level comparisons and hypothesis decisions |
| `experiments/` | data generation, E1 (fusion), development runs and tuning, confirmatory stream runs, figures and tables |
| `eisf/experience2.py` | EI-SFP v2 controller, v2 baselines (paid-label gate, recency kNN, local GP, BOCPD, ADWIN, periodic) |
| `PREREGISTRATION.md` | hypotheses, decision rule and frozen settings (tag `freeze-1`) |
| `PREREGISTRATION_v2.md` | second-phase hypotheses H8-H16 (tag `freeze-2`) |
| `eisf/tep.py` | third phase: Tennessee Eastman soft-sensor task, models, perception, process monitors |
| `PREREGISTRATION_v3.md` | third-phase hypotheses H17-H21 (tag `freeze-3`) |
| `manuscript/` | LaTeX sources: `main.tex` (Springer, phases 1-2) and `main_eaai.tex` (Elsevier, Engineering Applications of Artificial Intelligence, phases 1-3) |

## Reproduce

Python 3.11, numpy 2.4, scipy 1.17, matplotlib.

```
python experiments/gen_data.py heat 0 1 2 100 101 102 103 104 105 106 107 108 109
python experiments/gen_data.py burgers 100 101 102 103 104 105 106 107 108 109
python experiments/e2_streams.py heat dev dev_heat_e2          # development only
python experiments/tune_dev.py                                   # development only
python experiments/e2_streams.py heat confirm confirm_heat
python experiments/e2_streams.py burgers confirm confirm_burgers
python experiments/e1_fusion.py heat
python experiments/make_results.py
python -m pytest tests
```

Second phase (after `freeze-2`; `results/chain_v2.sh` runs the confirmatory part in order):

```
python experiments/v2_gen.py heat; python experiments/v2_gen.py burgers; python experiments/v2_gen.py rd
python experiments/v2_tune_dev.py                                # development only (before freeze-2)
python experiments/v2_streams.py rd confirm2 v2_confirm_rd
python experiments/v2_streams.py burgers confirm2 v2_confirm_burgers
python experiments/v2_streams.py heat confirm2 v2_confirm_heat
python experiments/v2_memory_causality.py
python experiments/v2_e1_noninf.py
python experiments/v2_dsim_v1.py heat; python experiments/v2_dsim_v1.py burgers
python experiments/v2_scaling.py                                 # timings: run alone
python experiments/make_results_v2.py
```

### Third phase
Download the data first (see `data/tep/README.md`), then:
```
python experiments/v3_tep_streams.py dev v3_tep_dev          # development (before freeze-3)
python experiments/v3_tep_streams.py confirm v3_tep_confirm  # confirmatory test runs
python experiments/v3_tep_causality.py                       # paired histories
python experiments/v3_tep_streams.py confirm v3_tep_confirm_delay10 10   # post hoc: measured results learned after the analyzer delay
python experiments/v3_tep_causality.py 10
python experiments/make_results_v3.py && python experiments/make_results_v3.py _delay10 && python experiments/write_results_v3_tex.py
```

## Honest scope

* Human experience is used only as a source of functional design principles. Nothing here models the brain, and nothing claims subjective experience.
* Costs are in units of one simulator run. The escalation cost is assumed (20 in the main runs; 5 and 100 in a sensitivity study).
* All three physical systems are small, simulated testbeds.
* Each baseline family is represented by its best member chosen on the evaluation data; EI-SFP settings were chosen on heat development streams only.

License: MIT.
