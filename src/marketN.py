# Part A (owner: Artemis): the market.
import numpy as np
import pandas as pd
from math import sqrt

try:
    from numba import njit
except ImportError:
    def njit(f=None, **kw):
        return f if f is not None else (lambda g: g)

YEAR = 252
BURN = YEAR


N_CROWD = 100
N_FUND = 40
N_SL = 30
N_DEALER = 30

EPS, H = 0.0005, 0.8
SIG_N = 0.0059
LAMBDA = 0.3
C_SL = 0.005
G_DEALER = 0.1 / N_DEALER


@njit
def _crowd_path(T, burn, N, eps, h, seed):
    np.random.seed(seed)
    n = N // 2
    t = 0.0
    xs = np.empty(T + burn + 1)
    xs[0] = n / N
    for day in range(T + burn):
        while True:
            up = (N - n) * (eps + h * n / N)
            dn = n * (eps + h * (N - n) / N)
            t += np.random.exponential(1.0 / (up + dn))
            if t > day + 1.0:
                t = day + 1.0
                break
            if np.random.random() < up / (up + dn):
                n += 1
            else:
                n -= 1
        xs[day + 1] = n / N
    return xs[burn:]


def crowd_paths(T, seeds, N=N_CROWD, eps=EPS, h=H, burn=300):
    return np.array([_crowd_path(T, burn, N, eps, h, int(s)) for s in seeds])


def news_paths(T, seeds):
    out = np.zeros((len(seeds), T + 1))
    for i, s in enumerate(seeds):
        out[i, 1:] = np.random.default_rng(10_000 + int(s)).standard_normal(T)
    return out


def fundamental(ETA, mu_d, sig_n=SIG_N):
    T1 = ETA.shape[1]
    return mu_d * np.arange(T1) + sig_n * np.cumsum(ETA, axis=1)


def walrasian_anchor(X, V, kappa):
    return V + kappa * (2 * X - 1)


class EWMAVol:

    def __init__(self, n, lam=0.97, start=0.20, floor=0.15):
        self.lam, self.floor = lam, floor
        self.var_d = np.full(n, start ** 2 / YEAR)

    def update(self, r):
        self.var_d = self.lam * self.var_d + (1 - self.lam) * r ** 2

    @property
    def sigma(self):
        return np.maximum(np.sqrt(self.var_d * YEAR), self.floor)

    @property
    def sigma_raw(self):
        return np.sqrt(self.var_d * YEAR)


def facts(r):
    r = np.asarray(r, float)
    a, rc = np.abs(r), r - r.mean()
    ac = lambda v, l: np.corrcoef(v[l:], v[:-l])[0, 1]
    return {"vol": r.std() * sqrt(YEAR),
            "kurt": np.mean(rc ** 4) / rc.std() ** 4,
            "skew": np.mean(rc ** 3) / rc.std() ** 3,
            "acf1": ac(r, 1),
            "acf_abs5": ac(a, 5),
            "acf_abs20": ac(a, 20),
            "leverage": np.corrcoef(r[:-1], a[1:])[0, 1],
            "crash_per_1000d": 1000 * np.mean(rc < -5 * r.std())}


def facts_table(P, burn=BURN):
    return pd.DataFrame([facts(x) for x in np.diff(P[:, burn:], axis=1)])


def calibrate_kappa(run, target_vol, grid, n_rep=40):
    vols = np.array([facts_table(run(k, n_rep))["vol"].values for k in grid])
    best = float(grid[np.argmin(np.abs(vols.mean(axis=1) - target_vol))])
    return best, vols


class StopLossTraders:

    def __init__(self, n_rep, n, c, s_range=(0.05, 0.15), rule="time", wait=(20, 60), b=0.05, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n, self.c, self.rule, self.wait, self.b = n, c, rule, wait, b
        self.log_keep = np.log(1 - self.rng.uniform(*s_range, size=(n_rep, max(n, 1))))[:, :n]
        self.inside = np.ones((n_rep, n), bool)
        self.ref = np.zeros((n_rep, n))
        self.exit_p = np.zeros((n_rep, n))
        self.wait_left = np.zeros((n_rep, n), int)
        self.buy_next = np.zeros((n_rep, n), bool)
        self.slip_sum = np.zeros(n_rep)
        self.n_stops = np.zeros(n_rep, int)
        self.logging = False

    def start(self, p0):
        self.ref[:] = p0[:, None]

    def position(self, extra_out=0):
        return -self.c * ((~self.inside).sum(axis=1) + extra_out)

    def clear(self, A, solve, lam):
        if self.n == 0:
            return solve(A)
        buy = (~self.inside) & (self.wait_left <= 0) if self.rule == "time" else self.buy_next.copy()
        out_before = (~self.inside).sum(axis=1) - buy.sum(axis=1)
        lev = np.where(self.inside, self.ref + self.log_keep, -np.inf)
        hit = np.zeros_like(self.inside)
        for _ in range(self.n + 1):
            p = solve(A - lam * self.c * (out_before + hit.sum(axis=1)))
            new = lev > p[:, None]
            if (new == hit).all():
                break
            hit = new
        P = np.broadcast_to(p[:, None], hit.shape)
        if self.logging:
            self.slip_sum += np.where(hit, lev - P, 0.0).sum(axis=1)
            self.n_stops += hit.sum(axis=1)
        self.inside[hit] = False
        self.exit_p[hit] = P[hit]
        self.wait_left[hit] = self.rng.integers(self.wait[0], self.wait[1] + 1, size=int(hit.sum()))
        self.inside[buy] = True
        self.ref[buy] = P[buy]
        self.ref = np.where(self.inside, np.maximum(self.ref, P), self.ref)
        self.wait_left -= ~self.inside
        self.buy_next = (~self.inside) & (P > self.exit_p + np.log(1 + self.b))
        return p

    def slippage(self):
        return self.slip_sum / np.maximum(self.n_stops, 1)
