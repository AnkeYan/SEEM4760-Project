"""Sequential predictive intervals for the time-split selected HDP-HMM.

The 2010-2011 validation period selected kappa=0. The model is refit on
2000-2011 and evaluated on 2012-2013. This is a retrospective check: earlier
exploration of the project had already inspected some of these calendar months.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gaussian_hmm import logsumexp
from sticky_hdp_hmm import StickyHDPHMM

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "validation"


def main() -> None:
    d = pd.read_csv(ROOT / "data" / "processed" / "monthly_returns_processed.csv")
    train = d.excess_log_return.iloc[:144].to_numpy()
    test = d.excess_log_return.iloc[144:].to_numpy()
    months = d.month.iloc[144:].to_numpy()
    selected = json.loads((OUT / "extended_validation_summary.json").read_text(encoding="utf-8"))
    kappa = float(selected["selected_hdp_kappa"])
    model = StickyHDPHMM(k_max=10, alpha=5, gamma=1, kappa=kappa,
                         iterations=1600, burn=600, thin=10, seed=82).fit(train)
    active_counts = np.array([np.sum(draw.occupancy > 0) for draw in model.draws])
    modal_count = int(np.bincount(active_counts).argmax())
    candidates = [draw for draw in model.draws
                  if np.sum(draw.occupancy > 0) == modal_count]
    representative = min(candidates,
                         key=lambda draw: np.sum((draw.occupancy > 0) & (draw.occupancy < 3)))
    occupied = np.flatnonzero(representative.occupancy > 0)
    ordered = occupied[np.argsort(representative.means[occupied])]
    state_rows = []
    for rank, j in enumerate(ordered, 1):
        state_rows.append({"representative_state_by_mean": rank,
                           "mean_monthly_excess_return": float(representative.means[j]),
                           "monthly_volatility": float(np.sqrt(representative.variances[j])),
                           "months_in_training_path": int(representative.occupancy[j]),
                           "self_transition_probability": float(representative.transition[j, j])})
    pd.DataFrame(state_rows).to_csv(OUT / "selected_hdp_representative_states.csv", index=False)
    rng = np.random.default_rng(476095)
    states = []
    for draw in model.draws:
        state = draw.beta.copy()
        for t, value in enumerate(train):
            if t:
                state = state @ draw.transition
            density = np.exp(StickyHDPHMM._emission_logpdf(
                np.array([value]), draw.means, draw.variances)[0])
            state *= density
            state /= state.sum()
        states.append(state)

    log_weights = np.zeros(len(model.draws))
    rows = []
    for month, value in zip(months, test):
        predicted = np.array([state @ draw.transition
                              for state, draw in zip(states, model.draws)])
        weights = np.exp(log_weights - logsumexp(log_weights))
        predictive_mean = float(sum(weights[i] * predicted[i] @ draw.means
                                    for i, draw in enumerate(model.draws)))
        chosen = rng.choice(len(model.draws), size=10000, p=weights)
        simulated = np.empty(len(chosen))
        for i, draw in enumerate(model.draws):
            mask = chosen == i
            count = int(mask.sum())
            if count:
                z = rng.choice(model.k_max, size=count, p=predicted[i])
                simulated[mask] = rng.normal(draw.means[z], np.sqrt(draw.variances[z]))
        q025, q05, q95, q975 = np.quantile(simulated, [.025, .05, .95, .975])
        log_likelihood = np.empty(len(model.draws))
        for i, draw in enumerate(model.draws):
            emission = StickyHDPHMM._emission_logpdf(
                np.array([value]), draw.means, draw.variances)[0]
            log_joint = np.log(np.maximum(predicted[i], 1e-300)) + emission
            log_likelihood[i] = float(logsumexp(log_joint))
            states[i] = np.exp(log_joint - log_likelihood[i])
        log_weights += log_likelihood
        rows.append({"month": month, "observed_excess_return": value,
                     "predictive_mean": predictive_mean,
                     "predictive_q025": q025, "predictive_q05": q05,
                     "predictive_q95": q95, "predictive_q975": q975,
                     "inside_90pct_interval": q05 <= value <= q95,
                     "inside_95pct_interval": q025 <= value <= q975,
                     "width_90pct_interval": q95 - q05,
                     "width_95pct_interval": q975 - q025})

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "selected_hdp_2012_2013_intervals.csv", index=False)
    summary = {"model": "HDP-HMM selected within family by 2010-2011 validation",
               "kappa": kappa, "test_months": len(frame),
               "mean_active_states": float(active_counts.mean()),
               "active_states_q05_q95": [float(v) for v in np.quantile(active_counts, [.05, .95])],
               "representative_state_count": modal_count,
               "coverage_90pct": float(frame.inside_90pct_interval.mean()),
               "coverage_95pct": float(frame.inside_95pct_interval.mean()),
               "mean_width_90pct": float(frame.width_90pct_interval.mean()),
               "mean_width_95pct": float(frame.width_95pct_interval.mean()),
               "predictive_mean_rmse": float(np.sqrt(np.mean(
                   (frame.observed_excess_return - frame.predictive_mean) ** 2))),
               "note": "Monte Carlo intervals; retrospective time split, not fully virgin data after earlier exploration."}
    (OUT / "selected_hdp_2012_2013_intervals_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
