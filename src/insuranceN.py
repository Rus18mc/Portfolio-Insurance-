# Part B (owner: Ruslan): options and the option dealers.
import numpy as np
from math import exp, sqrt
from scipy.stats import norm

YEAR = 252
R = 0.03
K_REL = 0.90


def bs_d1(S, K, r, sig, tau):
    return (np.log(S / K) + (r + 0.5 * sig ** 2) * tau) / (sig * np.sqrt(tau))


def bs_put(S, K, r, sig, tau):
    d1 = bs_d1(S, K, r, sig, tau)
    d2 = d1 - sig * np.sqrt(tau)
    return K * np.exp(-r * tau) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_call(S, K, r, sig, tau):
    d1 = bs_d1(S, K, r, sig, tau)
    return S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d1 - sig * np.sqrt(tau))


def bs_put_delta(S, K, r, sig, tau):
    return norm.cdf(bs_d1(S, K, r, sig, tau)) - 1.0


def bs_gamma(S, K, r, sig, tau):
    return norm.pdf(bs_d1(S, K, r, sig, tau)) / (S * sig * np.sqrt(tau))


def g_crit(sig, tau):
    return sig * np.sqrt(tau) / norm.pdf(0.0)


class OptionDealers:

    def __init__(self, n_rep, n, g_each, r=R, K_rel=K_REL, tau_floor=42, sig_floor=0.15):
        self.n, self.g = n, g_each * n
        self.r, self.K_rel, self.tau_floor = r, K_rel, tau_floor
        if self.g > 0:
            assert self.g < g_crit(sig_floor, tau_floor / YEAR), "book above g_crit"
        m = max(n, 1)
        self.age = (np.arange(m) * YEAR // m)[None, :].repeat(n_rep, axis=0)
        self.logK = np.zeros((n_rep, m))
        self.cash = np.zeros((n_rep, m))
        self.shares = np.zeros((n_rep, m))
        self.logging = False

    def start(self, p0, sigma):
        self.logK[:] = (p0 + np.log(self.K_rel))[:, None]
        S = np.exp(p0)[:, None]
        tau0 = (YEAR - self.age) / YEAR
        self.cash[:] = bs_put(S, self.K_rel * S, self.r, sigma[:, None], tau0)

    def hedge(self, p, sigma):
        tau = np.maximum(YEAR - self.age - 1, self.tau_floor) / YEAR
        sig = sigma[:, None]
        d1 = (p[:, None] - self.logK + (self.r + 0.5 * sig ** 2) * tau) / (sig * np.sqrt(tau))
        return norm.cdf(d1) - 1.0, norm.pdf(d1) / (sig * np.sqrt(tau))

    def solve(self, A, sigma, iters=40):
        if self.g == 0:
            return A.copy()
        p = A.copy()
        for _ in range(iters):
            h, sg = self.hedge(p, sigma)
            step = (p - A - self.g * h.mean(axis=1)) / (1 - self.g * sg.mean(axis=1))
            p = p - step
            if np.max(np.abs(step)) < 1e-13:
                break
        return p

    def trade_and_book(self, p, sigma):
        if self.n == 0:
            return np.zeros(len(p))
        S = np.exp(p)[:, None]
        h, _ = self.hedge(p, sigma)
        self.cash = self.cash * exp(self.r / YEAR) - (h - self.shares) * S
        self.shares = h
        self.age += 1
        exp_now = self.age >= YEAR
        if exp_now.any():
            Snew = np.broadcast_to(S, exp_now.shape)
            sig = np.broadcast_to(sigma[:, None], exp_now.shape)
            prem = bs_put(Snew, self.K_rel * Snew, self.r, sig, 1.0)
            self.cash = np.where(exp_now, prem - self.shares * Snew, self.cash)
            self.logK = np.where(exp_now, np.log(self.K_rel * Snew), self.logK)
            self.age = np.where(exp_now, 0, self.age)
        return self.g * self.shares.mean(axis=1)


def investor_outcomes(win, sigma0, r=R, K_rel=K_REL, W0=100.0, b_reentry=0.05):

    S = np.exp(win)
    n, Y1 = S.shape
    Y = Y1 - 1
    P0 = bs_put(1.0, K_rel, r, sigma0, 1.0)
    n_pp = W0 / (1.0 + P0)
    F = n_pp * K_rel
    L = F / W0
    ST = S[:, -1]
    W_bh = W0 * ST
    W_pp = n_pp * np.maximum(ST, K_rel)

    below = S[:, 1:] < L[:, None]
    hit = below.any(axis=1)
    t_hit = np.where(hit, below.argmax(axis=1) + 1, Y)
    t_exe = np.minimum(t_hit + 1, Y)
    S_exe = S[np.arange(n), t_exe]
    W_sl = np.where(hit, W0 * S_exe * np.exp(r * (Y - t_exe) / YEAR), W_bh)
    overshoot = np.where(hit, np.log(L / S_exe), np.nan)

    units, cash = np.full(n, W0), np.zeros(n)
    pend = np.zeros(n, int)
    for t in range(1, Y + 1):
        cash = cash * exp(r / YEAR)
        s = S[:, t]
        sell, buy = pend == -1, pend == 1
        cash = np.where(sell, units * s, cash); units = np.where(sell, 0.0, units)
        units = np.where(buy, cash / s, units); cash = np.where(buy, 0.0, cash)
        pend[:] = 0
        if t < Y:
            pend[(units > 0) & (s < L)] = -1
            pend[(units == 0) & (s > L * (1 + b_reentry))] = 1
    W_re = cash + units * ST

    return {"W_bh": W_bh, "W_pp": W_pp, "W_sl": W_sl, "W_sl_re": W_re,
            "F": F, "L": L, "premium": n_pp * P0, "hit": hit, "overshoot": overshoot}
