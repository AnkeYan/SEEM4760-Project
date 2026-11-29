# Fixed-state Gaussian HMM baseline

Input: monthly S&P 500 excess log return. First 134 months (2000-01 to 2011-02) train; final 34 months (2011-03 to 2013-12) test.
LIBOR is provisionally interpreted as a monthly decimal rate. Confirm this against Assignment 2 before final submission.

The test metric is sequential one-step predictive log density with parameters fitted only on training data. Test observations update the state filter but do not refit parameters.

| States | Train log likelihood | Test log predictive density | Test mean log density | Selected seed |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 235.969 | 64.262 | 1.890 | 5 |
| 3 | 240.281 | 63.288 | 1.861 | 6 |
| 4 | 243.157 | 63.040 | 1.854 | 2 |

Best held-out score among fixed-state models: K=2.

Ten random starts were fitted for each K. The selected run has the highest training likelihood within its K; every run is retained in the diagnostics table.

Important: these are unconstrained maximum-likelihood finite Gaussian HMM baselines. They are not the sticky HDP-HMM result.

## Initialization sensitivity
- K=2: test log score range 64.262 to 64.262; 10/10 runs reached the numerical tolerance.
- K=3: test log score range 63.288 to 63.288; 10/10 runs reached the numerical tolerance.
- K=4: test log score range 63.040 to 63.178; 10/10 runs reached the numerical tolerance.
