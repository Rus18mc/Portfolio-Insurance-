# Part C (owner: Pavel): statistical tests, each reported with H0 or H1, statistic, p-value, effect size with a
# confidence interval, the number of replications and an assumption check.
import numpy as np
from math import sqrt
from scipy import stats

ALPHA = 0.05


def _t_ci(x, level=0.95):
    x = np.asarray(x, float)
    half = stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / sqrt(len(x))
    return x.mean() - half, x.mean() + half


def normality(x):
    p = stats.shapiro(np.asarray(x, float)).pvalue
    return {"shapiro_p": p, "normal_at_5pct": bool(p >= ALPHA)}


def one_sample_t(x, alternative, label, effect_name="mean"):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    t = stats.ttest_1samp(x, 0.0, alternative=alternative)
    w = stats.wilcoxon(x, alternative=alternative)
    lo, hi = _t_ci(x)
    return {"label": label, "test": "one-sample t-test", "n": len(x), "statistic": float(t.statistic),
            "p": float(t.pvalue), "effect": effect_name, "estimate": float(x.mean()), "ci_low": lo, "ci_high": hi,
            "cohen_d": float(x.mean() / x.std(ddof=1)), **normality(x), "wilcoxon_p": float(w.pvalue)}


def paired_t(a, b, alternative, label):
    d = np.asarray(a, float) - np.asarray(b, float)
    res = one_sample_t(d, alternative, label, "mean paired difference")
    res["test"] = "paired t-test"
    res["mean_a"], res["mean_b"] = float(np.mean(a)), float(np.mean(b))
    return res


def hodges_lehmann(d):
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def paired_wilcoxon(a, b, alternative, label, B=2000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    w = stats.wilcoxon(d, alternative=alternative)
    rng = np.random.default_rng(seed)
    boot = [hodges_lehmann(d[rng.integers(0, len(d), len(d))]) for _ in range(B)]
    ranks = stats.rankdata(np.abs(d))
    r_rb = (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()
    return {"label": label, "test": "Wilcoxon signed-rank (paired)", "n": len(d), "statistic": float(w.statistic),
            "p": float(w.pvalue), "effect": "Hodges-Lehmann estimate of the paired shift", "estimate": hodges_lehmann(d),
            "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
            "rank_biserial": float(r_rb), "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
            **normality(d)}


def sign_test(a, b, alternative, label):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    k = int((d < 0).sum()) if alternative == "less" else int((d > 0).sum())
    p = stats.binomtest(k, len(d), 0.5, alternative="greater").pvalue
    return {"label": label, "test": "Sign test (paired)", "n": int(len(d)), "n_in_predicted_direction": k,
            "p": float(p)}


def per_replication_slopes(levels, M):
    w = np.asarray(levels, float)
    wc = w - w.mean()
    return (M - M.mean(axis=1, keepdims=True)) @ wc / (wc @ wc)


def holm(pvals, alpha=ALPHA):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def size_check(n_rep=100, n_sim=500, seed=0):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_sim):
        s = per_replication_slopes([0, .05, .1, .15, .2, .3], rng.standard_normal((n_rep, 6)))
        hits += stats.ttest_1samp(s, 0.0).pvalue < 0.05
    return hits / n_sim
