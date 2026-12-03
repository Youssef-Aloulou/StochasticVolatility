"""Maximum de vraisemblance du SV-GARCH (tâche 3), avec le filtre continu des tâches 1-2."""
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

from sv_pf.svgarch_pf import bootstrap_filter

PARAMS = {"SV-GARCH": ["gamma", "alpha", "beta", "varphi"], "GARCH": ["gamma", "alpha", "beta"]}
START = {"SV-GARCH": [0.05, 0.85, 0.10, 0.5], "GARCH": [0.05, 0.85, 0.10]}


def to_theta(z):
    """z (libre) -> theta : gamma > 0, alpha, beta > 0, alpha + beta < 1, |varphi| < 1."""
    d = 1.0 + np.exp(z[1]) + np.exp(z[2])
    theta = [np.exp(z[0]), np.exp(z[1]) / d, np.exp(z[2]) / d]
    if len(z) == 4:
        theta.append(np.tanh(z[3]))
    return np.array(theta)


def to_z(theta):
    """Inverse de to_theta."""
    g, a, b = theta[:3]
    z = [np.log(g), np.log(a / (1 - a - b)), np.log(b / (1 - a - b))]
    if len(theta) == 4:
        z.append(np.arctanh(theta[3]))
    return np.array(z)


def garch_variance(theta, y):
    """Variance du GARCH(1,1) : v_{t+1} = gamma + alpha v_t + beta y_t^2."""
    g, a, b = theta
    v = np.empty(len(y))
    v[0] = g / (1 - a - b)
    for t in range(1, len(y)):
        v[t] = g + a * v[t - 1] + b * y[t - 1] ** 2
    return v


def loglik_terms(model, theta, y, M=500, seed=42, burn=1000):
    """Contributions log f(y_t | y_1:t-1) : filtre continu (SV-GARCH) ou formule exacte (GARCH)."""
    if model == "SV-GARCH":
        return bootstrap_filter(y, *theta, M=M, burn=burn, seed=seed, return_terms=True)[3]
    v = garch_variance(theta, y)
    return -0.5 * (np.log(2 * np.pi * v) + y**2 / v)


def opg_se(terms, z, h=1e-3):
    """Écarts-types OPG (comme l'article), calculés en z puis ramenés à theta (méthode delta)."""
    E = h * np.eye(len(z))
    S = np.column_stack([(terms(z + e) - terms(z - e)) / (2 * h) for e in E])    # scores, T x k
    J = np.column_stack([(to_theta(z + e) - to_theta(z - e)) / (2 * h) for e in E])
    return np.sqrt(np.diag(J @ np.linalg.inv(S.T @ S) @ J.T))


def fit(model, y, M=500, seed=42, burn=1000, start=None, verbose=True):
    """Estime model ("SV-GARCH" ou "GARCH") par BFGS sur la log-vraisemblance moyenne."""
    y = np.asarray(y, dtype=float)
    T, t0 = len(y), time.time()

    def terms(z):  # même seed à chaque appel : nombres aléatoires communs
        return loglik_terms(model, to_theta(z), y, M, seed, burn)

    z0 = to_z(START[model] if start is None else start)
    res = minimize(lambda z: -terms(z).sum() / T, z0, method="BFGS",
                   jac="3-point", options={"finite_diff_rel_step": 1e-3, "gtol": 1e-4})
    theta, ll, se = to_theta(res.x), terms(res.x).sum(), opg_se(terms, res.x)
    if model == "SV-GARCH":
        theta[3] = abs(theta[3])  # varphi et -varphi donnent le même modèle
    k = len(theta)
    out = {"model": model, "T": T, "theta": dict(zip(PARAMS[model], theta.tolist())),
           "se": dict(zip(PARAMS[model], se.tolist())), "loglik": float(ll),
           "AIC": float(-2 * ll + 2 * k), "BIC": float(-2 * ll + k * np.log(T)),
           "n_iter": int(res.nit), "max_gradient": float(np.abs(res.jac).max() * T),
           "seconds": time.time() - t0}
    if verbose:
        print(f"{model}: logL = {ll:.2f} ({out['seconds']:.0f}s, {res.nit} itérations, "
              f"gradient max = {out['max_gradient']:.3f})")
    return out


def loglik_sd(theta, y, M, n_seeds=10, burn=1000):
    """Écart-type de log L_hat(theta) sur n_seeds graines : le bruit de Monte Carlo du filtre."""
    ll = [bootstrap_filter(y, *theta, M=M, burn=burn, seed=s)[2] for s in range(n_seeds)]
    return np.std(ll, ddof=1)


def lr_test(fit_garch, fit_svgarch):
    """Rapport de vraisemblance GARCH (varphi = 1) contre SV-GARCH, et p-valeur chi2(1)."""
    lr = 2 * (fit_svgarch["loglik"] - fit_garch["loglik"])
    return lr, chi2.sf(lr, df=1)


# Article (Pitt, Malik & Doucet 2014), tableaux 6 à 9 : (estimation, écart-type)
PAPER = {
    "1982-1989": {"SV-GARCH": {"gamma": (0.0703, 0.0123), "alpha": (0.6744, 0.0345), "beta": (0.2568, 0.0280),
                               "varphi": (0.0565, 0.2235), "loglik": -2632.5, "AIC": 5273.0, "BIC": 5295.4},
                  "GARCH": {"loglik": -2738.1, "AIC": 5482.2, "BIC": 5499.0}},
    "1995-2003": {"SV-GARCH": {"gamma": (0.0098, 0.0033), "alpha": (0.8878, 0.0123), "beta": (0.1041, 0.0110),
                               "varphi": (0.0112, 0.8464), "loglik": -3045.5, "AIC": 6099.0, "BIC": 6121.4},
                  "GARCH": {"loglik": -3074.5, "AIC": 6155.0, "BIC": 6171.8}},
    "2000-2008": {"SV-GARCH": {"gamma": (0.0076, 0.0018), "alpha": (0.8963, 0.0129), "beta": (0.1009, 0.0126),
                               "varphi": (0.0099, 0.8884), "loglik": -2844.3, "AIC": 5696.6, "BIC": 5718.0},
                  "GARCH": {"loglik": -2909.1, "AIC": 5824.2, "BIC": 5841.1}},
    "1987-2011": {"SV-GARCH": {"gamma": (0.0103, 0.0013), "alpha": (0.8620, 0.0068), "beta": (0.1338, 0.0055),
                               "varphi": (0.0112, 0.0155), "loglik": -8147.0, "AIC": 16305.0, "BIC": 16332.0},
                  "GARCH": {"loglik": -8318.0, "AIC": 16642.0, "BIC": 16662.0}},
}


def compare_with_paper(fits, period):
    """Nos estimations à côté de celles de l'article pour une période."""
    rows = []
    for f in fits:
        ref = PAPER.get(period, {}).get(f["model"], {})
        for p in f["theta"]:
            est, se = ref.get(p, (np.nan, np.nan))
            rows.append([f["model"], p, f["theta"][p], f["se"][p], est, se])
        for c in ["loglik", "AIC", "BIC"]:
            rows.append([f["model"], c, f[c], np.nan, ref.get(c, np.nan), np.nan])
    cols = ["model", "param", "nous", "nous (e.-t.)", "article", "article (e.-t.)"]
    return pd.DataFrame(rows, columns=cols).set_index(["model", "param"])
