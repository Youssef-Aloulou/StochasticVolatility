"""SV-GARCH : simulation (Younes) et filtre bootstrap continu (Youssef, tâches 1-2).
Copiés du notebook 03 pour pouvoir les importer. Seul ajout (tâche 3) : return_terms."""
import numpy as np


def simulate_svgarch(T, gamma, alpha, beta, phi, burn=100, seed=None):
    """Simule (v, y) de longueur T pour le SV-GARCH."""
    rng = np.random.default_rng(seed)
    n = T + burn
    eps, xi = rng.standard_normal(n), rng.standard_normal(n)
    v, y = np.empty(n), np.empty(n)
    v[0] = gamma / (1.0 - alpha - beta)                 # moyenne inconditionnelle
    for t in range(n):
        y[t] = np.sqrt(v[t]) * eps[t]                   # observation
        if t < n - 1:
            zeta = phi * eps[t] + np.sqrt(1.0 - phi**2) * xi[t]
            v[t + 1] = gamma + alpha * v[t] + beta * v[t] * zeta**2   # propagation
    return v[burn:], y[burn:]                           # on jette le burn-in


def bootstrap_filter(y, gamma, alpha, beta, phi, M=100, burn=100, seed=42, optimize_weights=True, continuous=True,
                     return_terms=False):
    if (alpha + beta >= 1) or (gamma <= 0) or (alpha < 0) or (beta < 0) :
        return None, None, -np.inf
    rng = np.random.default_rng(seed)
    T = len(y)
    v_sample = np.full(M, gamma / (1 - alpha - beta))
    log_likelihood = 0
    log_lik_terms = np.empty(len(y))  # tâche 3 : log f(y_t | y_1:t-1)
    filtered_vol = []
    for _ in range(burn):
        v_sample = gamma + alpha * v_sample + beta * v_sample * rng.standard_normal(M) ** 2
    for t in range(T):
        if t > 0 :
            zeta = phi * y[t - 1] / np.sqrt(v_sample) + np.sqrt(1 - phi**2) * rng.standard_normal(M)
            updated_sample = gamma + alpha * v_sample + beta * v_sample * zeta ** 2
        else:
            # Avoids ignoring the first sample
            updated_sample = v_sample
        # Avoids NaNs on volatile days and keeps the same distribution
        if optimize_weights:
            log_weights = -0.5*np.log(2 * np.pi * updated_sample) - 0.5 * (y[t]**2) / updated_sample
            m = log_weights.max()
            stabilized_log_weights = log_weights - m
            stabilized_weights = np.exp(stabilized_log_weights)
            sum_stabilized_weights = np.sum(stabilized_weights)
            normalized_weights = stabilized_weights / sum_stabilized_weights
            # Can be verified mathematically
            log_lik_terms[t] = np.log(sum_stabilized_weights / M) + m  # tâche 3
            log_likelihood += log_lik_terms[t]
        # This can be discarded, or kept for clarity and debugging
        else:
            weights = 1/np.sqrt(2*np.pi * updated_sample) * np.exp(-(y[t]**2 / (2 * updated_sample)))
            normalized_weights = weights / weights.sum()
            log_lik_terms[t] = np.log(weights.sum() / M)  # tâche 3
            log_likelihood += log_lik_terms[t]
        filtered_vol.append(np.sum(normalized_weights * np.sqrt(updated_sample)))
        # Equivalent to dividing [0, 1] in M segments, and drawing once from each
        draws = (rng.uniform(size=M) + np.arange(M)) / M
        # Malik & Pitt (2011) with G = Id
        if continuous:
            sorted_sample_indices = np.argsort(updated_sample)
            sorted_sample = updated_sample[sorted_sample_indices]
            sorted_weights = normalized_weights[sorted_sample_indices]
            cdf = sorted_weights.cumsum() - sorted_weights / 2
            # Numpy method to interpolate the draws
            v_sample = np.interp(draws, cdf, sorted_sample)
        else:
            cdf = normalized_weights.cumsum()
            cdf[-1] = 1.0 # Better safe than sorry
            indices = np.searchsorted(cdf, draws)
            v_sample = updated_sample[indices]
    if return_terms:  # tâche 3
        return v_sample, np.array(filtered_vol), log_likelihood, log_lik_terms
    return v_sample, np.array(filtered_vol), log_likelihood
