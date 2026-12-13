# Part A (owner: Artemis): the simulation loop that puts the agents of Parts A and B into one market.
import numpy as np
from market import (YEAR, BURN, LAMBDA, C_SL, G_DEALER, N_SL, N_DEALER, EWMAVol,
                    fundamental, walrasian_anchor, StopLossTraders)
from insurance import OptionDealers


def simulate(X, ETA, kappa, mu_d, n_sl=N_SL, n_dealer=N_DEALER, lam=LAMBDA, c_sl=C_SL,
             g_each=G_DEALER, sl_kw=None, seed=0, burn=BURN):

    n, T1 = X.shape
    anchor = walrasian_anchor(X, fundamental(ETA, mu_d), kappa)
    log = {k: np.zeros((n, T1)) for k in ["p", "sigma", "z_sl", "h_dealer"]}
    log["x"] = X
    vol = EWMAVol(n)
    sl = StopLossTraders(n, n_sl, c_sl, seed=seed, **(sl_kw or {}))
    dl = OptionDealers(n, n_dealer, g_each)
    p0 = anchor[:, 0]
    log["p"][:, 0] = p0
    sl.start(p0)
    dl.start(p0, vol.sigma)
    for t in range(1, T1):
        if t == burn:
            sl.logging = dl.logging = True
        sig = vol.sigma
        solve = lambda A: dl.solve(A, sig)
        p = sl.clear(anchor[:, t], solve, lam)
        log["h_dealer"][:, t] = dl.trade_and_book(p, sig)
        log["z_sl"][:, t] = sl.position() if n_sl else 0.0
        log["sigma"][:, t] = sig
        vol.update(p - log["p"][:, t - 1])
        log["p"][:, t] = p
    log["sl"], log["dealers"] = sl, dl
    return log
