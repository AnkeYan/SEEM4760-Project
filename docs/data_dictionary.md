# Data dictionary and transformation protocol

## Source

Course file: `LogMonthlyReturns.csv`.

The source has 168 observations and three fields: an observation number, S&P 500 Monthly Return, and One-Month LIBOR.

## Time index

The user confirmed that the sample covers 2000 through 2013. Because 14 complete years equal 168 months, the working assumption is:

- observation 1 = 2000-01;
- observation 168 = 2013-12;
- no missing months.

This is a month label, not an invented trading date.

## Processed fields

| Field | Definition | Unit |
| --- | --- | --- |
| `obs` | Original sequential observation number | integer |
| `month` | Consecutive calendar month from 2000-01 | YYYY-MM |
| `sp500_log_return` | Original S&P 500 return column | decimal monthly return |
| `libor_monthly_rate` | Original One-Month LIBOR column | provisionally monthly decimal rate |
| `excess_log_return` | `sp500_log_return - log(1 + libor_monthly_rate)` | decimal monthly log return |
| `excess_return_approx` | `sp500_log_return - libor_monthly_rate` | decimal monthly approximation |
| `split` | First 134 rows train; final 34 rows test | category |

## Unresolved source definition

The One-Month LIBOR values look like monthly rates because the first value, 0.00483, corresponds to about 5.80% when multiplied by 12. This is an inference from magnitude, not confirmed metadata. Before the final report, check whether Assignment 2 divided an annualized LIBOR quote by 12 or used an ACT/360 conversion.

## Reproducibility rules

- Never overwrite the raw CSV.
- Keep every transformation in `src/prepare_data.py`.
- Never shuffle observations for train/test evaluation.
- In a new analysis, reserve a future block for final comparison before selecting hyperparameters. The first exploratory runs in this project inspected the original final 34 months repeatedly. The later 120/24/24 time split selects K and kappa using 2010-2011, but its final 2012-2013 block is not fully unseen relative to the earlier exploration. Report this limitation explicitly.

