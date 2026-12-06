# Pre-registration of the confirmatory analysis (written before the confirmatory runs)

Development data: heat streams with seeds 0-2 (all four scenarios), used to build the controller and to choose three
settings (D0, lam_min, eps; `experiments/tune_dev.py`). Nothing else was tuned on the stream results.
Confirmatory data: heat streams with seeds 100-109 and the Burgers streams with seeds 100-109 (Burgers was never run
before the freeze; its surrogate ensemble is trained only after the freeze, with the same code and settings).
Frozen code and settings: git tag `freeze-1`.

Settings chosen on the development streams (54-point grid, mean relative regret to the hindsight oracle 0.129; runner-up
0.138): prior change size D0 = 0.06, floor change rate lam_min = 1/5000 per episode, spot-check rate eps = 0.005,
change size learned from surprises only (dmode = 0). All other settings are as written in `eisf/experience.py`
(lam_max = 1/30, gamma = 0.25, gamma_D = 0.3, w0 = 0.5, memory cap 800, kernel width = median validation distance,
alpha = 0.01, c_exp = 0.05, c_esc = 20, prior fault error 0.02). Sensitivity runs after the confirmation (c_esc = 5
and 100) are labelled exploratory.

Decision rule for "A beats B": the mean over the 10 seeds of the paired difference J(A) - J(B) is negative and its
95% t interval excludes zero. J = mean over the 2,000 episodes of (compute cost + kappa x absolute error). Hypotheses
H2-H5 and H7 are evaluated at kappa = 300, 1000 and 3000 in every listed scenario; a hypothesis is supported only if
every listed comparison holds. Partial support is reported as a share of comparisons.

| | Hypothesis | Comparison | Falsified if |
|---|---|---|---|
| H1 | One-pass structural fusion is at least as accurate as matched alternatives at lower sequential depth | E1: test MAE of SFP vs MLP-wide (matched parameters), ATT and SEQ, 4-32 sensors, 3 seeds | SFP's MAE is higher than that of the matched MLP or of the iterative SEQ model at any sensor count |
| H2 | Experience reliability (age decay) improves decisions under change | ei vs conf and vs ei_no_decay; abrupt, gradual, volatile | no improvement over confidence-only gating |
| H3 | Online change-rate estimation improves adaptation | ei vs ei_fixed_lam (lam = 1/400); all scenarios | no improvement over a fixed rate |
| H4 | Selective act/verify/escalate reduces total cost | ei vs the best of the fixed policies and the tuned baseline families (chosen on the confirmatory data, generous to the baselines); all scenarios | a fixed or baseline policy is as good or better |
| H5 | Verified experience beats self-reinforcement | ei vs self; abrupt, gradual, volatile | self-reinforcement is as good or better |
| H6 | The benefits generalize | H2, H4 and H5 re-evaluated on the Burgers streams | benefits disappear on the independent benchmark |
| H7 | Contextual (structural) perception with re-acquisition beats feature-only perception | ei vs ei_feature_only and vs ei_no_perception; all scenarios | no improvement |

Negative results will be reported as such.
