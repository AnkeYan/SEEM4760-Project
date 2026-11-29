from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "LogMonthlyReturns.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_PATH = PROCESSED_DIR / "monthly_returns_processed.csv"
SUMMARY_PATH = PROCESSED_DIR / "data_summary.json"


def autocorrelation(values: np.ndarray, lag: int) -> float:
    left = values[:-lag]
    right = values[lag:]
    return float(np.corrcoef(left, right)[0, 1])


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    if raw.shape != (168, 3):
        raise ValueError(f"Expected 168 rows and 3 columns, found {raw.shape}")

    raw.columns = ["obs", "sp500_log_return", "libor_monthly_rate"]
    expected_obs = np.arange(1, 169)
    if not np.array_equal(raw["obs"].to_numpy(), expected_obs):
        raise ValueError("Observation numbers must run consecutively from 1 to 168")
    if raw.isna().any().any():
        raise ValueError("Missing values found in the source data")

    months = pd.period_range("2000-01", periods=len(raw), freq="M").astype(str)
    processed = raw.copy()
    processed.insert(1, "month", months)
    processed["excess_log_return"] = (
        processed["sp500_log_return"]
        - np.log1p(processed["libor_monthly_rate"])
    )
    processed["excess_return_approx"] = (
        processed["sp500_log_return"]
        - processed["libor_monthly_rate"]
    )
    processed["split"] = np.where(processed["obs"] <= 134, "train", "test")

    returns = processed["sp500_log_return"].to_numpy(dtype=float)
    squared = returns**2
    min_idx = int(np.argmin(returns))
    max_idx = int(np.argmax(returns))
    summary = {
        "observations": int(len(processed)),
        "first_month": str(processed.iloc[0]["month"]),
        "last_month": str(processed.iloc[-1]["month"]),
        "train_observations": int((processed["split"] == "train").sum()),
        "test_observations": int((processed["split"] == "test").sum()),
        "sp500_mean": float(np.mean(returns)),
        "sp500_sample_std": float(np.std(returns, ddof=1)),
        "negative_month_share": float(np.mean(returns < 0)),
        "minimum_return": float(returns[min_idx]),
        "minimum_return_month": str(processed.iloc[min_idx]["month"]),
        "maximum_return": float(returns[max_idx]),
        "maximum_return_month": str(processed.iloc[max_idx]["month"]),
        "return_acf_lag1": autocorrelation(returns, 1),
        "squared_return_acf_lag1": autocorrelation(squared, 1),
        "libor_first_value": float(processed.iloc[0]["libor_monthly_rate"]),
        "libor_unit_status": "unconfirmed; provisionally treated as monthly decimal rate",
        "date_status": "calendar months inferred from complete 2000-2013 span",
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    processed.to_csv(PROCESSED_PATH, index=False, float_format="%.12g")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote {PROCESSED_PATH}")
    print(f"Wrote {SUMMARY_PATH}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

