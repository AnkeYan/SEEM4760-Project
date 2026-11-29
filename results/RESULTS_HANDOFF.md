# Results handoff for report and slides

> Historical first-split results. For the report and presentation, use `TEAM_HANDOFF_zh-TW.md` as the current handoff; it adds the time-split validation, 90% and 95% interval results, one-factor prior checks, and caveats about prior inspection of the test period.

## What was run
168 monthly observations indexed 2000-01 to 2013-12; 134 train and 34 sequential test.
Finite Gaussian HMMs with K=2, 3, 4 and ten random starts per K; sticky Gaussian weak-limit HDP-HMM with multiple seeds, Kmax and kappa settings.

## Held-out comparison
| Model | Test log predictive density |
| --- | ---: |
| Gaussian HMM K=2 | 64.262 |
| Gaussian HMM K=3 | 63.288 |
| Gaussian HMM K=4 | 63.040 |
| Sticky HDP-HMM main (Kmax=10, kappa=10, seed=0) | 65.507 |

## Data summary
Full-sample mean monthly S&P 500 return 0.0014; standard deviation 0.0457; skewness -0.73; excess kurtosis 1.30.
Lag-one return ACF 0.145; squared-return ACF 0.272. Detailed plots and extremes are in results/eda/.

In the main run, occupied states average 3.13 across posterior draws; states with at least three assigned months average 2.80.
Across three main-setting seeds, test scores range 65.495 to 65.683.
Raw S&P 500 return sensitivity: 65.957 (different target; do not compare its score directly with excess-return models).
Test 90% predictive interval coverage: 97.1%, mean width 0.1374; 95% coverage: 97.1%, mean width 0.1759. Predictive mean RMSE: 0.0376. Intervals use Monte Carlo sampling and are approximate.

## Posterior predictive checks
7/7 selected training-summary metrics fall within model-generated 90% intervals. See posterior_predictive_checks.csv for each metric.
Test coverage above 90% suggests broad predictive intervals for this short holdout; it does not establish sharp forecasts.

## Interpretation rules
- Use predictive scores, active-state distributions, and monthly state frequencies. State numbers are arbitrary.
- Do not claim the model has precisely three true economic regimes or that the modest score difference proves superiority.
- LIBOR monthly-rate interpretation is provisional. Verify against Assignment 2 before submission.
- The displayed state path frequencies use within-draw mean ordering. This can mix components when the number of occupied states changes.
- Initial sensitivity runs used 30 retained draws each. Longer independent chains are summarized below; a scalar convergence check does not validate every parameter.

## Files for figures and tables
- `results/baseline/baseline_summary.csv` and `baseline_state_parameters.csv`
- `results/eda/eda_summary.json`, `autocorrelations.csv`, and SVG plots
- `results/hdp_hmm/sensitivity_summary.csv` and `posterior_predictive_checks.csv`
- SVG figures in both results directories.

## Representative occupied states
One representative draw has 3 occupied states. Its parameters and transition matrix are in representative_occupied_states.csv and representative_transition_matrix.csv. This is a single posterior draw, not a posterior average or a proof of unique economic regimes.
The posterior_change_probabilities.csv series is invariant to state label permutations and is more reliable for marking candidate regime boundaries.

## Longer-chain diagnostic
Four independent chains (1,600 iterations, 600 burn-in, 100 retained draws each) yield mean occupied-state counts 3.23-3.37 and held-out scores 65.582-65.655.
Classical split R-hat for occupied-state count: 0.999. This checks one label-invariant scalar; it does not certify convergence of all model parameters.
Pooled occupied-state mean 3.31; empirical 5-95% range 2-5.

## Prior sensitivity
| alpha | gamma | Mean occupied states | Held-out score |
| ---: | ---: | ---: | ---: |
| 2 | 0.5 | 2.76 | 65.277 |
| 5 | 1 | 3.60 | 65.318 |
| 10 | 3 | 5.12 | 65.471 |

Occupied-state count changes substantially with alpha and gamma while held-out scores remain close. Report state count as prior-sensitive, and avoid claiming that the data uniquely determine precisely three regimes.
