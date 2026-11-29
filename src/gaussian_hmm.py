from __future__ import annotations

from dataclasses import dataclass

import numpy as np


LOG_2PI = float(np.log(2.0 * np.pi))


def logsumexp(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    stable = maximum + np.log(np.sum(np.exp(values - maximum), axis=axis, keepdims=True))
    if axis is None:
        return np.asarray(stable.squeeze())
    return np.squeeze(stable, axis=axis)


def softmax_log(log_values: np.ndarray) -> np.ndarray:
    return np.exp(log_values - logsumexp(log_values))


@dataclass
class FitResult:
    log_likelihood: float
    iterations: int
    converged: bool


class GaussianHMM1D:
    """Univariate Gaussian HMM estimated by Baum-Welch EM.

    This implementation is intentionally small and dependency-light. It is used
    for course baselines, not as the HDP-HMM implementation.
    """

    def __init__(
        self,
        n_states: int,
        *,
        max_iter: int = 500,
        tol: float = 1e-7,
        min_variance: float = 1e-6,
        initial_self_transition: float = 0.85,
        random_state: int = 0,
    ) -> None:
        if n_states < 1:
            raise ValueError("n_states must be positive")
        self.n_states = int(n_states)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.min_variance = float(min_variance)
        self.initial_self_transition = float(initial_self_transition)
        self.random_state = int(random_state)
        self.start_probs_: np.ndarray | None = None
        self.trans_mat_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.variances_: np.ndarray | None = None
        self.fit_result_: FitResult | None = None

    def _check_fitted(self) -> None:
        if any(
            value is None
            for value in (self.start_probs_, self.trans_mat_, self.means_, self.variances_)
        ):
            raise RuntimeError("Model has not been fitted")

    def _initialize(self, observations: np.ndarray) -> None:
        rng = np.random.default_rng(self.random_state)
        quantiles = np.linspace(0.1, 0.9, self.n_states)
        means = np.quantile(observations, quantiles)
        jitter_scale = max(float(np.std(observations, ddof=1)) * 0.05, 1e-4)
        means = means + rng.normal(0.0, jitter_scale, size=self.n_states)
        means.sort()
        global_variance = max(float(np.var(observations, ddof=1)), self.min_variance)

        if self.n_states == 1:
            trans = np.ones((1, 1), dtype=float)
        else:
            off_diag = (1.0 - self.initial_self_transition) / (self.n_states - 1)
            trans = np.full((self.n_states, self.n_states), off_diag, dtype=float)
            np.fill_diagonal(trans, self.initial_self_transition)

        self.start_probs_ = np.full(self.n_states, 1.0 / self.n_states)
        self.trans_mat_ = trans
        self.means_ = means
        self.variances_ = np.full(self.n_states, global_variance)

    def _log_emissions(self, observations: np.ndarray) -> np.ndarray:
        self._check_fitted()
        diff = observations[:, None] - self.means_[None, :]
        return -0.5 * (
            LOG_2PI
            + np.log(self.variances_)[None, :]
            + (diff**2) / self.variances_[None, :]
        )

    def _forward(self, log_emissions: np.ndarray) -> tuple[np.ndarray, float]:
        log_start = np.log(np.clip(self.start_probs_, 1e-300, None))
        log_trans = np.log(np.clip(self.trans_mat_, 1e-300, None))
        time_steps = log_emissions.shape[0]
        log_alpha = np.empty_like(log_emissions)
        log_alpha[0] = log_start + log_emissions[0]
        for t in range(1, time_steps):
            log_alpha[t] = log_emissions[t] + logsumexp(
                log_alpha[t - 1][:, None] + log_trans,
                axis=0,
            )
        return log_alpha, float(logsumexp(log_alpha[-1]))

    def _backward(self, log_emissions: np.ndarray) -> np.ndarray:
        log_trans = np.log(np.clip(self.trans_mat_, 1e-300, None))
        time_steps = log_emissions.shape[0]
        log_beta = np.zeros_like(log_emissions)
        for t in range(time_steps - 2, -1, -1):
            log_beta[t] = logsumexp(
                log_trans + log_emissions[t + 1][None, :] + log_beta[t + 1][None, :],
                axis=1,
            )
        return log_beta

    def _expectation(
        self, observations: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        log_emissions = self._log_emissions(observations)
        log_alpha, log_likelihood = self._forward(log_emissions)
        log_beta = self._backward(log_emissions)

        log_gamma = log_alpha + log_beta - log_likelihood
        gamma = np.exp(log_gamma)
        gamma /= gamma.sum(axis=1, keepdims=True)

        log_trans = np.log(np.clip(self.trans_mat_, 1e-300, None))
        xi_sum = np.zeros((self.n_states, self.n_states), dtype=float)
        for t in range(len(observations) - 1):
            log_xi = (
                log_alpha[t][:, None]
                + log_trans
                + log_emissions[t + 1][None, :]
                + log_beta[t + 1][None, :]
                - log_likelihood
            )
            xi = np.exp(log_xi - logsumexp(log_xi))
            xi_sum += xi
        return gamma, xi_sum, log_likelihood

    def fit(self, observations: np.ndarray) -> "GaussianHMM1D":
        y = np.asarray(observations, dtype=float).reshape(-1)
        if len(y) < max(5, self.n_states * 2):
            raise ValueError("Too few observations for the requested number of states")
        if not np.isfinite(y).all():
            raise ValueError("Observations contain non-finite values")

        self._initialize(y)
        previous = -np.inf
        converged = False
        final_likelihood = -np.inf

        for iteration in range(1, self.max_iter + 1):
            gamma, xi_sum, log_likelihood = self._expectation(y)
            weights = gamma.sum(axis=0) + 1e-12

            self.start_probs_ = np.clip(gamma[0], 1e-12, None)
            self.start_probs_ /= self.start_probs_.sum()

            trans = xi_sum + 1e-8
            self.trans_mat_ = trans / trans.sum(axis=1, keepdims=True)

            self.means_ = (gamma * y[:, None]).sum(axis=0) / weights
            centered = y[:, None] - self.means_[None, :]
            variances = (gamma * centered**2).sum(axis=0) / weights
            self.variances_ = np.maximum(variances, self.min_variance)

            final_likelihood = log_likelihood
            if iteration > 1 and abs(log_likelihood - previous) < self.tol:
                converged = True
                break
            previous = log_likelihood

        self.fit_result_ = FitResult(final_likelihood, iteration, converged)
        return self

    def score(self, observations: np.ndarray) -> float:
        y = np.asarray(observations, dtype=float).reshape(-1)
        _, log_likelihood = self._forward(self._log_emissions(y))
        return log_likelihood

    def smoothed_probabilities(self, observations: np.ndarray) -> np.ndarray:
        y = np.asarray(observations, dtype=float).reshape(-1)
        gamma, _, _ = self._expectation(y)
        return gamma

    def filtered_probabilities(self, observations: np.ndarray) -> np.ndarray:
        y = np.asarray(observations, dtype=float).reshape(-1)
        log_alpha, _ = self._forward(self._log_emissions(y))
        return np.vstack([softmax_log(row) for row in log_alpha])

    def viterbi(self, observations: np.ndarray) -> np.ndarray:
        y = np.asarray(observations, dtype=float).reshape(-1)
        log_emissions = self._log_emissions(y)
        log_start = np.log(np.clip(self.start_probs_, 1e-300, None))
        log_trans = np.log(np.clip(self.trans_mat_, 1e-300, None))
        delta = np.empty_like(log_emissions)
        psi = np.zeros_like(log_emissions, dtype=int)
        delta[0] = log_start + log_emissions[0]
        for t in range(1, len(y)):
            candidates = delta[t - 1][:, None] + log_trans
            psi[t] = np.argmax(candidates, axis=0)
            delta[t] = np.max(candidates, axis=0) + log_emissions[t]
        path = np.empty(len(y), dtype=int)
        path[-1] = int(np.argmax(delta[-1]))
        for t in range(len(y) - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def one_step_log_scores(
        self,
        training_observations: np.ndarray,
        test_observations: np.ndarray,
    ) -> np.ndarray:
        train = np.asarray(training_observations, dtype=float).reshape(-1)
        test = np.asarray(test_observations, dtype=float).reshape(-1)
        filtered = self.filtered_probabilities(train)[-1]
        scores = []
        for value in test:
            predicted_state = filtered @ self.trans_mat_
            log_density = -0.5 * (
                LOG_2PI
                + np.log(self.variances_)
                + ((value - self.means_) ** 2) / self.variances_
            )
            log_joint = np.log(np.clip(predicted_state, 1e-300, None)) + log_density
            score = float(logsumexp(log_joint))
            scores.append(score)
            filtered = np.exp(log_joint - score)
        return np.asarray(scores)

    def reorder_states(self, order: np.ndarray) -> None:
        self._check_fitted()
        order = np.asarray(order, dtype=int)
        if not np.array_equal(np.sort(order), np.arange(self.n_states)):
            raise ValueError("order must be a permutation of state indices")
        self.start_probs_ = self.start_probs_[order]
        self.means_ = self.means_[order]
        self.variances_ = self.variances_[order]
        self.trans_mat_ = self.trans_mat_[np.ix_(order, order)]

    def sort_by_mean(self) -> None:
        self.reorder_states(np.argsort(self.means_))

    def sample(self, n_observations: int, random_state: int = 0) -> tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        rng = np.random.default_rng(random_state)
        states = np.empty(n_observations, dtype=int)
        values = np.empty(n_observations, dtype=float)
        states[0] = rng.choice(self.n_states, p=self.start_probs_)
        values[0] = rng.normal(self.means_[states[0]], np.sqrt(self.variances_[states[0]]))
        for t in range(1, n_observations):
            states[t] = rng.choice(self.n_states, p=self.trans_mat_[states[t - 1]])
            values[t] = rng.normal(
                self.means_[states[t]], np.sqrt(self.variances_[states[t]])
            )
        return values, states

