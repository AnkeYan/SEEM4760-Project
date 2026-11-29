# SEEM4760 HDP-HMM project

This workspace keeps the original course data, processed data, model code, tests, and results separate.

## Contents

- `data/raw/` — the course CSV (168 monthly observations).
- `data/processed/` — the transformed monthly return series and summary.
- `src/` and `tests/` — reproducible models, analysis scripts, and validation checks.
- `results/` — numerical results, charts, and the [Chinese team handoff](results/TEAM_HANDOFF_zh-TW.md).
- `output/pdf/` — the shareable project guide and team handoff PDFs.

Install Python dependencies with `pip install -r requirements.txt` before running the scripts. PDF regeneration additionally uses the Noto Sans TC font; the PDFs themselves are included.

## Current results

The modeling and validation runs are complete. The report/PPT handoff, including the five model inventory, time-split comparison, 90% and 95% predictive intervals, and caveats, is in [`results/TEAM_HANDOFF_zh-TW.md`](results/TEAM_HANDOFF_zh-TW.md). The earlier `results/RESULTS_HANDOFF.md` describes the first exploratory split only.

## Data assumptions

- The 168 rows are treated as consecutive months from 2000-01 through 2013-12.
- The S&P 500 column is provisionally treated as a log monthly return, based on the supplied filename.
- The One-Month LIBOR column is provisionally treated as a monthly decimal rate. This must be checked against the Assignment 2 calculation.
- The original CSV in `data/raw/` is never overwritten.
- The main transformed series is `sp500_log_return - log(1 + libor_monthly_rate)`.

## Run order

```powershell
python src/prepare_data.py
python src/run_eda.py
python tests/validate_gaussian_hmm.py
python src/run_baselines.py
python tests/validate_sticky_hdp_hmm.py
python src/run_hdp_hmm.py
python src/convergence_checks.py
python src/prior_sensitivity.py
python src/final_checks.py
python tests/validate_inference.py
python src/extended_validation.py
python src/diagnostic_summary.py
python src/one_factor_prior.py
python src/selected_model_intervals.py
```

## Outputs

- `data/processed/monthly_returns_processed.csv`
- `data/processed/data_summary.json`
- `results/baseline/baseline_summary.csv`
- `results/baseline/baseline_run_diagnostics.csv`
- `results/baseline/baseline_state_parameters.csv`
- `results/baseline/baseline_state_probabilities.csv`
- `results/baseline/baseline_report.md`
- SVG comparison and state-timeline charts under `results/baseline/`

## Baseline interpretation

The 2-state, 3-state, and 4-state HMMs do not receive bull/bear labels in advance. They only receive a fixed number of Gaussian states. Economic labels are assigned after estimation from each state's mean, volatility, persistence, and calendar periods.

