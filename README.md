# Experience-Informed Structural Fusion Processing (EI-SFP)

Leon Sandler, Independent Researcher, sandler.leon@gmail.com, ORCID 0009-0007-4584-808X

This repository holds the code, pre-registration and results for the manuscript *"From Human Experience to Machine Intelligence: A Memory-Grounded Architecture for Structural Perception and Adaptive Decision-Making in Scientific Computing"*, prepared for **Machine Learning for Computational Science and Engineering** (Springer Nature).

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

All data are simulated: a 2-D heat-transfer system and 1-D viscous Burgers flow, each with hidden changes of the physics, unfamiliar inputs and sensor faults.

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
| `PREREGISTRATION.md` | hypotheses, decision rule and frozen settings (tag `freeze-1`) |
| `manuscript/` | LaTeX source (Springer Nature template) and figure scripts |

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

## Honest scope

* Human experience is used only as a source of functional design principles. Nothing here models the brain, and nothing claims subjective experience.
* Costs are in units of one simulator run. The escalation cost is assumed (20 in the main runs; 5 and 100 in a sensitivity study).
* Both physical systems are small, simulated testbeds.

License: MIT.
