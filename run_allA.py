# Part C (owner: Pavel): runs every experiment of the report and writes all tables, figures and numbers.
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent / "src"))
from market import (YEAR, BURN, N_CROWD, N_FUND, N_SL, N_DEALER, EPS, H, SIG_N, LAMBDA, C_SL,
                    G_DEALER, crowd_paths, news_paths, facts, facts_table, calibrate_kappa)
from insurance import R, K_REL, bs_put, bs_call, bs_put_delta, bs_gamma, g_crit
from benchmarks import all_strategies, ewma_sigma, gaussian_paths, bootstrap_paths, split_history
from simulation import simulate
from analysis import (ALPHA, one_sample_t, paired_t, paired_wilcoxon, sign_test,
                      per_replication_slopes, holm, size_check)

t_start = time.time()
ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.figsize": (9, 3.6), "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
NAVY, CLAY, MIST, RUST, AMBER, SAGE = "#0F3D73", "#2E77B8", "#B9C6D6", "#C2553F", "#C98A2B", "#3F7F5F"
NUM = {}


def say(*a):
    print(f"[{time.time() - t_start:6.0f}s]", *a, flush=True)


px = pd.read_csv(ROOT / "data" / "stockdata.csv", parse_dates=["Date"])
r_data = np.diff(np.log(px["GSPC"].values))
MU_D, SD_D = float(r_data.mean()), float(r_data.std())
SP = pd.Series(facts(r_data))
NUM["data"] = {"instrument": "S&P 500 index (^GSPC), daily close", "first": str(px["Date"].iloc[0].date()),
               "last": str(px["Date"].iloc[-1].date()), "n_returns": len(r_data),
               "mu_annual": MU_D * YEAR, "vol_annual": SD_D * np.sqrt(YEAR), "worst_day": float(r_data.min()),
               "facts": SP.to_dict()}
say("data", NUM["data"]["first"], NUM["data"]["last"])


import os
SMOKE = os.environ.get("SMOKE") == "1"
N_REP = 8 if SMOKE else 100
T = BURN + 9 * YEAR
SEEDS = np.arange(N_REP)
X = crowd_paths(T, SEEDS)
ETA = news_paths(T, SEEDS)
NUM["design"] = {"n_rep": N_REP, "T": T, "burn": BURN, "steps_after_burn": T - BURN,
                 "agents": {"crowd": N_CROWD, "fundamentalists": N_FUND, "stop_loss": N_SL, "dealers": N_DEALER},
                 "total_agents": N_CROWD + N_FUND + N_SL + N_DEALER}
say("crowd paths ready")


h = 1e-4
NUM["checks"] = {
    "put_lecture7": float(bs_put(100, 100, .05, .2, 1.0)),
    "parity_gap": float(abs(bs_call(100, 100, .05, .2, 1) - bs_put(100, 100, .05, .2, 1) - (100 - 100 * np.exp(-.05)))),
    "delta_fd_gap": float(abs((bs_put(100 + h, 90, R, .2, 1) - bs_put(100 - h, 90, R, .2, 1)) / (2 * h) - bs_put_delta(100, 90, R, .2, 1))),
    "gamma_fd_gap": float(abs((bs_put(101, 90, R, .2, 1) - 2 * bs_put(100, 90, R, .2, 1) + bs_put(99, 90, R, .2, 1)) - bs_gamma(100, 90, R, .2, 1))),
    "g_crit_floor": float(g_crit(0.15, 42 / YEAR)), "g_baseline": G_DEALER * N_DEALER,
    "slope_test_size": size_check(),
    "share_extreme_crowd": float(np.mean((X < 0.2) | (X > 0.8))),
}
say("checks", NUM["checks"])


run_base = lambda k, n: simulate(X[:n], ETA[:n], k, MU_D)["p"]
k_grid = np.round(np.arange(0.16, 0.301, 0.02), 2)
KAPPA, vols_k = calibrate_kappa(run_base, SP["vol"], k_grid, n_rep=4 if SMOKE else 40)
NUM["calibration"] = {"kappa": KAPPA, "grid": k_grid.tolist(), "mean_vol": vols_k.mean(axis=1).tolist(),
                      "sd_vol": vols_k.std(axis=1).tolist(), "target": float(SP["vol"])}
plt.figure(figsize=(6.5, 3.4))
plt.errorbar(k_grid, vols_k.mean(axis=1), yerr=vols_k.std(axis=1), fmt="o-", color=NAVY, capsize=3, label="model, mean ± sd, 40 replications")
plt.axhline(SP["vol"], color=RUST, ls="--", label="S&P 500, 2007-2016"); plt.axvline(KAPPA, color=MIST, lw=2)
plt.xlabel(r"$\kappa$"); plt.ylabel("annual volatility"); plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(FIG / "fig_calibration.png", dpi=170); plt.close()
say("kappa*", KAPPA)


def run(**kw):
    return simulate(X, ETA, KAPPA, MU_D, **kw)


def investor_years(out):
    p, sig = out["p"], out["sigma"]
    res = []
    for k in range(9):
        s = BURN + k * YEAR
        win = p[:, s:s + YEAR + 1] - p[:, [s]]
        res.append(all_strategies(win, sig[:, s + 1]))
    stack = lambda key: np.stack([o[key] for o in res], axis=1)
    return {k: stack(k) for k in ["W_bh", "W_pp", "W_sl", "W_sl_re", "W_cppi", "F", "hit", "overshoot"]}


def shortfall(inv, key):
    return np.maximum(inv["F"] - inv[key], 0.0)


base = run()
F0 = facts_table(base["p"])
r_g = np.random.default_rng(1).normal(MU_D, SD_D, len(r_data))
val = pd.DataFrame({"S&P 500": SP, "model mean": F0.mean(), "model sd": F0.std(), "Gaussian": pd.Series(facts(r_g))})
val.to_csv(RES / "validation.csv")
NUM["validation"] = val.to_dict()
pd.DataFrame({"p": base["p"][0], "r": np.r_[np.nan, np.diff(base["p"][0])], "sigma_ewma": base["sigma"][0],
              "x_crowd": base["x"][0], "z_stoploss": base["z_sl"][0], "h_dealers": base["h_dealer"][0]}
             ).to_csv(RES / "log_baseline_rep0.csv", index_label="t")
say("baseline", F0.mean().round(3).to_dict())


lags = np.arange(1, 61)
acf = lambda v, l: np.corrcoef(v[l:], v[:-l])[0, 1]
acf_data = [acf(np.abs(r_data), l) for l in lags]
rb = np.diff(base["p"][:, BURN:], axis=1)
acf_model = np.array([[acf(np.abs(x), l) for l in lags] for x in rb])
acf_gauss = [acf(np.abs(r_g), l) for l in lags]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(lags, acf_data, color=RUST, lw=2, label="S&P 500")
m, s = acf_model.mean(0), acf_model.std(0)
ax[0].plot(lags, m, color=NAVY, lw=2, label=f"model baseline, mean of {N_REP}")
ax[0].fill_between(lags, m - s, m + s, color=NAVY, alpha=0.15, label="± 1 sd across replications")
ax[0].plot(lags, acf_gauss, color=MIST, lw=1.5, label="Gaussian")
ax[0].set_xlabel("lag, days"); ax[0].set_title(r"autocorrelation of $|r_t|$ (volatility clustering)"); ax[0].legend(fontsize=8)
n = len(r_data)
ax[1].plot(r_data, color=RUST, lw=0.5, label="S&P 500")
ax[1].plot(rb[0][:n] - 0.15, color=NAVY, lw=0.5, label="model, replication 0 (shifted by -0.15)")
ax[1].set_xlabel("day"); ax[1].set_title("daily log returns"); ax[1].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.savefig(FIG / "fig_facts.png", dpi=170); plt.close()


t_axis = np.arange(T + 1)
fig, ax = plt.subplots(4, 1, figsize=(10, 7.2), sharex=True)
ax[0].plot(t_axis, base["p"][0], color=NAVY, lw=0.8); ax[0].set_ylabel("log price")
ax[1].plot(t_axis, base["sigma"][0], color=CLAY, lw=0.8); ax[1].set_ylabel("EWMA vol")
ax[2].plot(t_axis, base["x"][0], color=AMBER, lw=0.8); ax[2].set_ylabel("share optimists")
ax[3].plot(t_axis, base["z_sl"][0], color=RUST, lw=0.8, label="stop-loss holdings deviation")
ax[3].plot(t_axis, base["h_dealer"][0], color=SAGE, lw=0.8, label="dealers' hedge, g H")
ax[3].set_ylabel("insurers"); ax[3].legend(fontsize=8, loc="lower left"); ax[3].set_xlabel("step t")
for a in ax:
    a.axvspan(0, BURN, color=MIST, alpha=0.4)
plt.tight_layout(); plt.savefig(FIG / "fig_log.png", dpi=170); plt.close()


SL_LEVELS = [0, 10, 20, 30, 40, 60]
W_LEVELS = [n * C_SL for n in SL_LEVELS]
runs_sl = {n: (base if n == N_SL else run(n_sl=n)) for n in SL_LEVELS}
inv_sl = {n: investor_years(o) for n, o in runs_sl.items()}
say("stop-loss sweep done")

SF = {key: np.column_stack([shortfall(inv_sl[n], key).mean(axis=1) for n in SL_LEVELS])
      for key in ["W_sl", "W_pp", "W_cppi", "W_sl_re"]}
BR = {key: np.column_stack([(inv_sl[n][key] < inv_sl[n]["F"] - 1e-9).mean(axis=1) for n in SL_LEVELS])
      for key in ["W_sl", "W_pp", "W_cppi", "W_sl_re"]}
slopes_h1 = per_replication_slopes(W_LEVELS, SF["W_sl"]) * 0.10
H1 = one_sample_t(slopes_h1, "greater", "H1: stop-loss shortfall rises with the stop-loss share",
                  "slope of E[(F-W)+] per +10 p.p. of stop-loss capital")
tab_h1 = pd.DataFrame({"stop-loss traders": SL_LEVELS, "capital share": W_LEVELS,
                       "SL shortfall E[(F-W)+]": SF["W_sl"].mean(0), "SL P(W<F)": BR["W_sl"].mean(0),
                       "SL+re-entry shortfall": SF["W_sl_re"].mean(0), "SL+re-entry P(W<F)": BR["W_sl_re"].mean(0),
                       "CPPI shortfall": SF["W_cppi"].mean(0), "CPPI P(W<F)": BR["W_cppi"].mean(0),
                       "PP shortfall": SF["W_pp"].mean(0), "PP P(W<F)": BR["W_pp"].mean(0),
                       "E[W] SL": [inv_sl[n]["W_sl"].mean() for n in SL_LEVELS],
                       "E[W] PP": [inv_sl[n]["W_pp"].mean() for n in SL_LEVELS],
                       "E[W] CPPI": [inv_sl[n]["W_cppi"].mean() for n in SL_LEVELS],
                       "E[W] buy&hold": [inv_sl[n]["W_bh"].mean() for n in SL_LEVELS],
                       "stop slippage, %": [np.nan if n == 0 else 100 * runs_sl[n]["sl"].slippage().mean() for n in SL_LEVELS]})
tab_h1.to_csv(RES / "h1_table.csv", index=False)
NUM["H1"] = {"test": H1, "table": tab_h1.to_dict(orient="list")}

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
wpct = np.array(W_LEVELS) * 100
for key, lab, col in [("W_sl", "stop-loss", RUST), ("W_sl_re", "stop-loss + re-entry", AMBER), ("W_cppi", "CPPI", CLAY), ("W_pp", "protective put", NAVY)]:
    m = SF[key].mean(0); se = SF[key].std(0, ddof=1) / np.sqrt(N_REP)
    ax[0].errorbar(wpct, m, yerr=1.96 * se, fmt="o-", color=col, capsize=3, label=lab)
    ax[1].plot(wpct, BR[key].mean(0), "o-", color=col, label=lab)
ax[0].set_title("mean shortfall below the floor, E[(F - W)+]"); ax[0].set_xlabel("capital share of stop-loss traders, %"); ax[0].legend(fontsize=8)
ax[1].set_title("P(W_T < F)"); ax[1].set_xlabel("capital share of stop-loss traders, %")
ax[2].hist(slopes_h1, bins=30, color=CLAY)
ax[2].axvline(0, color="k", lw=1); ax[2].axvline(slopes_h1.mean(), color=RUST, lw=2, label=f"mean {slopes_h1.mean():.3f}")
ax[2].set_title("H1: per-replication slopes (per +10 p.p.)"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "fig_h1.png", dpi=170); plt.close()


fac_sl = {n: facts_table(runs_sl[n]["p"]) for n in SL_LEVELS}
H2 = paired_wilcoxon(fac_sl[N_SL]["leverage"].values, fac_sl[0]["leverage"].values, "less",
                     "H2: leverage with stop-loss traders (baseline) minus without")
tab_h2 = pd.DataFrame({f"w = {w:.0%}": fac_sl[n].mean() for n, w in zip(SL_LEVELS, W_LEVELS)})
tab_h2["S&P 500"] = SP
tab_h2.to_csv(RES / "h2_facts_by_stoploss_share.csv")


H2_sign = sign_test(fac_sl[N_SL]["leverage"].values, fac_sl[0]["leverage"].values, "less",
                    "H2 (confirmation): sign test, leverage with stop-loss traders minus without")
NUM["H2"] = {"test": H2, "sign_test": H2_sign, "table": tab_h2.to_dict()}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
d = fac_sl[N_SL]["leverage"].values - fac_sl[0]["leverage"].values
ax[0].hist(d, bins=30, color=CLAY); ax[0].axvline(0, color="k", lw=1)
ax[0].axvline(H2["estimate"], color=RUST, lw=2, label=f"Hodges-Lehmann {H2['estimate']:.3f}")
ax[0].set_title("H2: paired difference in leverage, baseline - no stop-loss"); ax[0].legend(fontsize=8)
for metric, col, lab in [("leverage", NAVY, "leverage corr(r_t, |r_t+1|)"), ("skew", RUST, "skewness / 10")]:
    m = np.array([fac_sl[n][metric].mean() for n in SL_LEVELS]) / (10 if metric == "skew" else 1)
    ax[1].plot(wpct, m, "o-", color=col, label=lab)
ax[1].axhline(SP["leverage"], color=NAVY, ls="--", lw=1, label="S&P 500 leverage")
ax[1].set_xlabel("capital share of stop-loss traders, %"); ax[1].legend(fontsize=8); ax[1].set_title("asymmetry in the market")
plt.tight_layout(); plt.savefig(FIG / "fig_h2.png", dpi=170); plt.close()
say("H2", H2["estimate"], H2["p"])


D_LEVELS = [0, 10, 20, 30, 40]
runs_d = {n: (base if n == N_DEALER else run(n_dealer=n)) for n in D_LEVELS}
fac_d = {n: facts_table(runs_d[n]["p"]) for n in D_LEVELS}
H3 = paired_t(fac_d[N_DEALER]["vol"].values, fac_d[0]["vol"].values, "greater",
              "H3: realised volatility with dealers (baseline) minus without")
tab_h3 = pd.DataFrame({"dealers": D_LEVELS, "book g": [n * G_DEALER for n in D_LEVELS],
                       "vol": [fac_d[n]["vol"].mean() for n in D_LEVELS],
                       "vol relative to no dealers (median)": [np.median(fac_d[n]["vol"] / fac_d[0]["vol"]) for n in D_LEVELS],
                       "leverage": [fac_d[n]["leverage"].mean() for n in D_LEVELS],
                       "kurt": [fac_d[n]["kurt"].mean() for n in D_LEVELS]})
tab_h3.to_csv(RES / "h3_table.csv", index=False)
NUM["H3"] = {"test": H3, "table": tab_h3.to_dict(orient="list")}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].scatter(fac_d[0]["vol"], fac_d[N_DEALER]["vol"], s=10, color=NAVY)
lim = [fac_d[0]["vol"].min() * 0.95, fac_d[N_DEALER]["vol"].max() * 1.05]
ax[0].plot(lim, lim, color="k", lw=1); ax[0].set_xlabel("vol without dealers"); ax[0].set_ylabel("vol with dealers (baseline)")
ax[0].set_title("H3: the same replication with and without dealers")
ax[1].plot(tab_h3["book g"], tab_h3["vol"], "o-", color=NAVY); ax[1].axhline(SP["vol"], color=RUST, ls="--", label="S&P 500")
ax[1].set_xlabel("dealers' book g"); ax[1].set_title("annual volatility"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "fig_h3.png", dpi=170); plt.close()
say("H3", H3["estimate"], H3["p"])


prim = [H1, H2, H3]
adj = holm([t["p"] for t in prim])
for t, a in zip(prim, adj):
    t["p_holm"] = float(a); t["reject_H0"] = bool(a < ALPHA)
NUM["H1"]["test"], NUM["H2"]["test"], NUM["H3"]["test"] = H1, H2, H3


bench = {}
for name, paths in [("GBM", gaussian_paths(20_000, MU_D, SD_D, 1)), ("bootstrap S&P 500", bootstrap_paths(r_data, 20_000, 20, 2))]:
    hist, year = split_history(paths)
    bench[name] = all_strategies(year, ewma_sigma(hist))
abm = {k: v.ravel() for k, v in investor_years(runs_sl[0]).items()}
bench["ABM (no stop-loss traders)"] = abm
abm15 = {k: v.ravel() for k, v in inv_sl[N_SL].items()}
bench["ABM baseline"] = abm15
ov = {k: o["overshoot"][o["hit"]] for k, o in bench.items()}
rows = []
for k, o in bench.items():
    F = o["F"]
    for key, lab in [("W_bh", "buy & hold"), ("W_pp", "protective put"), ("W_sl", "stop-loss"), ("W_sl_re", "stop-loss + re-entry"), ("W_cppi", "CPPI")]:
        W = o[key]; loss = 100 - W; v = np.quantile(loss, 0.95)
        rows.append({"environment": k, "strategy": lab, "E[W]": W.mean(), "sd": W.std(), "P(W<F)": np.mean(W < F - 1e-9),
                     "E[(F-W)+]": np.mean(np.maximum(F - W, 0)), "ES95 of loss": loss[loss >= v].mean(),
                     "P(stop fired)": o["hit"].mean() if key == "W_sl" else np.nan,
                     "P(W<F | fired)": np.mean((W < F - 1e-9)[o["hit"]]) if key == "W_sl" else np.nan,
                     "mean gap ln(L/S_exec)": np.nanmean(o["overshoot"]) if key == "W_sl" else np.nan})
tab_b = pd.DataFrame(rows)
tab_b.to_csv(RES / "benchmark_environments.csv", index=False)
NUM["benchmark"] = tab_b.to_dict(orient="records")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for k, col in zip(bench, [MIST, CLAY, AMBER, RUST]):
    ax[0].hist(100 * ov[k], bins=60, range=(-6, 14), density=True, histtype="step", lw=1.8, color=col,
               label=f"{k}: mean {100 * ov[k].mean():.2f}%")
ax[0].axvline(0, color="k", lw=0.8); ax[0].set_xlabel("execution gap ln(L / S_exec), %"); ax[0].legend(fontsize=7)
ax[0].set_title("how far below the stop level the sale happens")
sub = tab_b[tab_b.strategy.isin(["stop-loss", "stop-loss + re-entry", "CPPI", "protective put"])]
piv = sub.pivot(index="environment", columns="strategy", values="P(W<F)").loc[list(bench)]
piv.plot.bar(ax=ax[1], color=[CLAY, NAVY, RUST, AMBER], rot=15, fontsize=8)
ax[1].set_title("P(W_T < floor) by environment and strategy"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "fig_benchmark.png", dpi=170); plt.close()
say("benchmark done")


LAMS = [0.1, 0.2, 0.3, 0.4, 0.5]
sens = []
for lam in LAMS:
    if lam == LAMBDA:
        M = SF["W_sl"]
        lev = [fac_sl[n]["leverage"].mean() for n in SL_LEVELS]
    else:
        outs = {n: run(n_sl=n, lam=lam) for n in SL_LEVELS}
        M = np.column_stack([shortfall(investor_years(outs[n]), "W_sl").mean(axis=1) for n in SL_LEVELS])
        lev = [facts_table(outs[n]["p"])["leverage"].mean() for n in SL_LEVELS]
    s = per_replication_slopes(W_LEVELS, M) * 0.10
    t = one_sample_t(s, "greater", f"lambda = {lam}")
    sens.append({"lambda": lam, "slope": t["estimate"], "ci_low": t["ci_low"], "ci_high": t["ci_high"], "p": t["p"],
                 "cohen_d": t["cohen_d"], "shortfall_w0": M[:, 0].mean(), "shortfall_w30": M[:, -1].mean(),
                 "leverage_w0": lev[0], "leverage_w15": lev[3], "conclusion_holds": bool(t["p"] < ALPHA and t["estimate"] > 0)})
    say("sensitivity lambda", lam, round(t["estimate"], 4), t["p"])
tab_s = pd.DataFrame(sens); tab_s.to_csv(RES / "sensitivity_lambda.csv", index=False)
NUM["sensitivity"] = sens
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].errorbar(LAMS, tab_s["slope"], yerr=[tab_s["slope"] - tab_s["ci_low"], tab_s["ci_high"] - tab_s["slope"]], fmt="o-", color=NAVY, capsize=3)
ax[0].axhline(0, color="k", lw=1); ax[0].axvline(LAMBDA, color=MIST, lw=2)
ax[0].set_xlabel(r"price impact $\lambda$"); ax[0].set_title("H1 slope (per +10 p.p.) with 95% CI")
ax[1].plot(LAMS, tab_s["leverage_w15"], "o-", color=RUST, label="leverage, 15% stop-loss capital")
ax[1].plot(LAMS, tab_s["leverage_w0"], "o-", color=MIST, label="leverage, no stop-loss traders")
ax[1].axhline(SP["leverage"], color=NAVY, ls="--", lw=1, label="S&P 500"); ax[1].set_xlabel(r"price impact $\lambda$"); ax[1].legend(fontsize=8)
ax[1].set_title("leverage corr(r_t, |r_t+1|)")
plt.tight_layout(); plt.savefig(FIG / "fig_sensitivity.png", dpi=170); plt.close()


rob = {}
for name, kw in {"baseline": {}, "price-based re-entry (start-gain)": dict(sl_kw=dict(rule="price")),
                 "tight stops, s in [3%, 8%]": dict(sl_kw=dict(s_range=(0.03, 0.08))),
                 "copying switched off (h = 0)": "h0"}.items():
    if kw == "h0":
        o = simulate(crowd_paths(T, SEEDS, h=0.0), ETA, KAPPA, MU_D)
    else:
        o = base if not kw else run(**kw)
    f = facts_table(o["p"])
    inv = investor_years(o)
    rob[name] = {"vol": f["vol"].mean(), "kurt": f["kurt"].mean(), "skew": f["skew"].mean(), "acf1": f["acf1"].mean(),
                 "acf_abs5": f["acf_abs5"].mean(), "leverage": f["leverage"].mean(),
                 "SL shortfall": shortfall(inv, "W_sl").mean(), "SL P(W<F)": np.mean(inv["W_sl"] < inv["F"] - 1e-9)}
tab_r = pd.DataFrame(rob).T; tab_r.to_csv(RES / "robustness.csv")
NUM["robustness"] = tab_r.to_dict(orient="index")


allt = [H1, H2, H3]
summ = pd.DataFrame([{k: t.get(k) for k in ["label", "test", "n", "statistic", "p", "p_holm", "reject_H0", "effect",
                                             "estimate", "ci_low", "ci_high", "shapiro_p", "wilcoxon_p"]} for t in allt])
summ.to_csv(RES / "tests_summary.csv", index=False)
NUM["runtime_s"] = time.time() - t_start


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


json.dump(clean(NUM), open(RES / "numbers.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(summ.to_string())
say("done")
