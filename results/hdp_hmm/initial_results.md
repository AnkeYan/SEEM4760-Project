# Sticky Gaussian HDP-HMM: initial results

Weak-limit finite approximation with global beta ~ Dirichlet(gamma/K), sticky transition rows, Gaussian normal-inverse-gamma emissions, blocked FFBS Gibbs sampling.
Main setting: alpha=5, gamma=1, kappa=10, Kmax=10. 600 iterations, first 300 discarded, every 10th retained (30 draws).
The training sample has 134 months; the final 34 months are scored sequentially without refitting parameters.

Main run posterior active states: mean 3.13; median 3; 10-90% range 2-4.
Main run test log predictive density: 65.507.
Best finite HMM baseline: K=2, score 64.262.

## Sensitivity

| Kmax | kappa | seed | active mean | switches mean | test score |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 10 | 0 | 3.13 | 10.9 | 65.507 |
| 10 | 10 | 1 | 3.40 | 12.2 | 65.495 |
| 10 | 10 | 2 | 3.33 | 14.5 | 65.683 |
| 6 | 10 | 0 | 3.03 | 12.3 | 65.493 |
| 15 | 10 | 0 | 3.63 | 12.4 | 65.136 |
| 10 | 0 | 0 | 3.30 | 31.7 | 66.222 |
| 10 | 30 | 0 | 2.90 | 6.5 | 65.219 |

State parameter rows are sorted by emission mean within each draw. When the occupied state count changes, individual sorted state columns can mix distinct regimes; interpret occupancy and predictive scores first.
These are initial MCMC results. Confirm LIBOR units and run additional convergence checks before drawing final economic conclusions.
