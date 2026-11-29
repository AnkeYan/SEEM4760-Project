from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gaussian_hmm import GaussianHMM1D  # noqa: E402


def generate_sequence(n: int = 1200, seed: int = 4760) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    start = np.array([0.25, 0.50, 0.25])
    trans = np.array(
        [
            [0.94, 0.05, 0.01],
            [0.04, 0.92, 0.04],
            [0.01, 0.05, 0.94],
        ]
    )
    means = np.array([-0.045, 0.002, 0.030])
    stds = np.array([0.055, 0.018, 0.025])
    states = np.empty(n, dtype=int)
    values = np.empty(n, dtype=float)
    states[0] = rng.choice(3, p=start)
    values[0] = rng.normal(means[states[0]], stds[states[0]])
    for t in range(1, n):
        states[t] = rng.choice(3, p=trans[states[t - 1]])
        values[t] = rng.normal(means[states[t]], stds[states[t]])
    return values, states


def main() -> None:
    values, true_states = generate_sequence()
    candidates = []
    for seed in range(10):
        model = GaussianHMM1D(3, random_state=seed, max_iter=800).fit(values)
        candidates.append(model)
    model = max(candidates, key=lambda m: m.fit_result_.log_likelihood)
    model.sort_by_mean()
    predicted = model.viterbi(values)

    accuracy = float(np.mean(predicted == true_states))
    true_means = np.array([-0.045, 0.002, 0.030])
    mean_rmse = float(np.sqrt(np.mean((model.means_ - true_means) ** 2)))
    result = {
        "sequence_length": int(len(values)),
        "viterbi_state_accuracy_after_mean_ordering": accuracy,
        "mean_parameter_rmse": mean_rmse,
        "estimated_means": model.means_.tolist(),
        "estimated_standard_deviations": np.sqrt(model.variances_).tolist(),
        "log_likelihood": model.fit_result_.log_likelihood,
        "converged": model.fit_result_.converged,
    }

    output = ROOT / "results" / "baseline" / "synthetic_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

    if accuracy < 0.70:
        raise AssertionError(f"Synthetic state recovery too low: {accuracy:.3f}")
    if mean_rmse > 0.015:
        raise AssertionError(f"Synthetic parameter RMSE too high: {mean_rmse:.4f}")


if __name__ == "__main__":
    main()

