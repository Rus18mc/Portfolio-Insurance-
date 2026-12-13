# Part C (owner: Pavel): benchmarks for the representative investor.
import numpy as np
from math import exp
from insurance import YEAR, R, K_REL, investor_outcomes


def cppi_wealth(S, F, r=R, W0=100.0, m_cppi=4.0):
    n, Y1 = S.shape
    Y = Y1 - 1
    V = np.full(n, W0)
    floor0 = F * np.exp(-r * Y / YEAR)
    expo = np.minimum(m_cppi * np.maximum(V - floor0, 0), V)
    for t in range(1, Y + 1):
        V = expo * S[:, t] / S[:, t - 1] + (V - expo) * exp(r / YEAR)
        floor_t = F * np.exp(-r * (Y - t) / YEAR)
        expo = np.minimum(m_cppi * np.maximum(V - floor_t, 0), np.maximum(V, 0))
    W_cppi = V

    return W_cppi


def all_strategies(win, sigma0, r=R, K_rel=K_REL, W0=100.0, b_reentry=0.05, m_cppi=4.0):
    out = investor_outcomes(win, sigma0, r=r, K_rel=K_rel, W0=W0, b_reentry=b_reentry)
    out["W_cppi"] = cppi_wealth(np.exp(win), out["F"], r=r, W0=W0, m_cppi=m_cppi)
    return out


def ewma_sigma(logp_hist, lam=0.97, start=0.20, floor=0.15):
    var = np.full(logp_hist.shape[0], start ** 2 / YEAR)
    for r in np.diff(logp_hist, axis=1).T:
        var = lam * var + (1 - lam) * r ** 2
    return np.maximum(np.sqrt(var * YEAR), floor)


def gaussian_paths(n, mu_d, sd_d, seed, pre=120):
    z = np.random.default_rng(seed).normal(mu_d, sd_d, (n, pre + YEAR))
    return np.concatenate([np.zeros((n, 1)), np.cumsum(z, axis=1)], axis=1)


def bootstrap_paths(r, n, block=20, seed=0, pre=120):
    rng = np.random.default_rng(seed)
    L = pre + YEAR
    starts = rng.integers(0, len(r), size=(n, int(np.ceil(L / block))))
    z = r[(starts[..., None] + np.arange(block)) % len(r)].reshape(n, -1)[:, :L]
    return np.concatenate([np.zeros((n, 1)), np.cumsum(z, axis=1)], axis=1)


def split_history(paths, pre=120):
    hist = paths[:, :pre + 1]
    year = paths[:, pre:pre + YEAR + 1]
    return hist, year - year[:, :1]
