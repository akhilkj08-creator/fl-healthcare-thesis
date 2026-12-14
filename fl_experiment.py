#!/usr/bin/env python3
"""Federated learning simulator for Chapter 3 / Chapter 4 of the thesis.

Federated Learning Approaches for Privacy-Preserving Healthcare Data Analysis.

Usage
-----
  python fl_experiment.py run --data diabetic_data.csv --out results            # full grid (3,600 runs)
  python fl_experiment.py run --synthetic --seeds 2 --out smoke --quick          # smoke test, no data needed
  python fl_experiment.py analyse --out results                                  # tables, figures, summary

Outputs (in --out): runs.csv (one row per federated run), baselines.csv, meta.json,
then from `analyse`: tables/*.csv, figures/*.png, summary.md.
Dependencies: numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib.
"""
import argparse, json, math, os, time
import numpy as np, pandas as pd
from scipy.special import gammaln, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split

# ----------------------------- configuration (Chapter 3) ---------------------------------
SHARES = np.array([.40, .25, .15, .12, .08])
SCENARIOS = {"S0": None, "S1": 1.0, "S2": 0.1}          # Dirichlet alpha; None = IID
EPS_LEVELS = [np.inf, 8, 4, 2, 1, 0.5]
ROUNDS = [5, 10, 20, 50, 100]
MU_GRID = [0.01, 0.1, 1.0]
DELTA, CLIP, LR, LAM, BATCH, BYTES = 1e-5, 1.0, 0.5, 1e-4, 256, 4
ORDERS = list(range(2, 65))

# ----------------------------- data ------------------------------------------------------
def load_diabetes(path):
    df = pd.read_csv(path, na_values="?", low_memory=False)
    df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]   # death / hospice
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    y = (df["readmitted"] == "<30").astype(int).values
    df = df.drop(columns=["encounter_id", "patient_nbr", "readmitted"])
    df = df.loc[:, df.isna().mean() <= 0.5]                                  # drops weight etc.
    def grp(c):
        c = str(c)
        if c in ("nan", "?"): return "missing"
        if c.startswith("250"): return "diabetes"
        if c.startswith(("V", "E")): return "other"
        try: n = float(c)
        except ValueError: return "other"
        for lo, hi, name in [(390, 460, "circulatory"), (460, 520, "respiratory"), (520, 580, "digestive"),
                             (580, 630, "genitourinary"), (140, 240, "neoplasms"), (710, 740, "musculoskeletal"),
                             (800, 1000, "injury")]:
            if lo <= n < hi: return name
        return "other"
    for c in ("diag_1", "diag_2", "diag_3"):
        if c in df: df[c] = df[c].map(grp)
    for c in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        df[c] = df[c].astype(str)
    cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in df.columns if c not in cat]
    X = pd.get_dummies(df[cat].fillna("missing"), dtype=float)
    N = df[num].astype(float)
    # bounds from documentation-style fixed ranges, not from the data (no privacy cost)
    N = N.clip(lower=0)
    bounds = {"time_in_hospital": 14, "num_lab_procedures": 132, "num_procedures": 6, "num_medications": 81,
              "number_outpatient": 42, "number_emergency": 76, "number_inpatient": 21, "number_diagnoses": 16}
    for c in num:
        N[c] = (N[c] / bounds.get(c, max(N[c].max(), 1))).clip(0, 1)
    return pd.concat([N, X], axis=1).values.astype(np.float64), y

def synthetic(n=30000, d=60, seed=0):
    r = np.random.default_rng(seed)
    X = (r.random((n, d)) < 0.3).astype(float)
    w = r.normal(0, 0.6, d)
    p = 1 / (1 + np.exp(-(X @ w - 2.6)))
    return X, (r.random(n) < p).astype(int)

# ----------------------------- partitioning ----------------------------------------------
def partition(y, idx, scenario, rng, K=5):
    shares = SHARES if K == 5 else np.repeat(1 / K, K)
    if K == 10:
        shares = np.array([.2, .15, .12, .1, .1, .08, .08, .07, .06, .04]); shares /= shares.sum()
    alpha = SCENARIOS[scenario]
    if alpha is None:
        shares = np.repeat(1 / K, K)
        p = rng.permutation(idx)
        cuts = (np.cumsum(shares)[:-1] * len(p)).astype(int)
        return np.split(p, cuts)
    sites = [[] for _ in range(K)]
    for c in (0, 1):
        ic = rng.permutation(idx[y[idx] == c])
        props = rng.dirichlet(alpha * K * shares)
        props = np.maximum(props, 1e-3); props /= props.sum()
        cuts = (np.cumsum(props)[:-1] * len(ic)).astype(int)
        for k, part in enumerate(np.split(ic, cuts)): sites[k] += list(part)
    return [np.array(s) for s in sites]

# ----------------------------- privacy accounting ----------------------------------------
def rdp_sgm(q, sigma, steps):
    """Renyi DP of the sampled Gaussian mechanism (integer orders, Mironov et al. 2019)."""
    out = []
    if q >= 1.0:                      # no subsampling: plain Gaussian mechanism
        return np.array([steps * a / (2 * sigma ** 2) for a in ORDERS])
    for a in ORDERS:
        k = np.arange(a + 1)
        logb = gammaln(a + 1) - gammaln(k + 1) - gammaln(a - k + 1)
        t = logb + (a - k) * math.log1p(-q) + k * math.log(q) + (k * k - k) / (2 * sigma ** 2)
        out.append(steps * logsumexp(t) / (a - 1))
    return np.array(out)

def epsilon(q, sigma, steps, delta=DELTA):
    r = rdp_sgm(q, sigma, steps)
    return float(np.min(r + math.log(1 / delta) / (np.array(ORDERS) - 1)))

_cache = {}
def calibrate(q, steps, eps):
    key = (round(q, 6), steps, eps)
    if key in _cache: return _cache[key]
    lo, hi = 0.3, 2000.0
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if epsilon(q, mid, steps) > eps: lo = mid
        else: hi = mid
    _cache[key] = hi
    return hi

# ----------------------------- model code ------------------------------------------------
def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def add_bias(X): return np.hstack([X, np.ones((len(X), 1))])

def local_epoch(w, X, y, rng, wt, mu, sigma, steps, q):
    """One local epoch of (DP-)SGD with Poisson sampling. sigma=None means no DP."""
    n = len(y)
    for _ in range(steps):
        m = rng.random(n) < q
        if not m.any(): continue
        Xb, yb = X[m], y[m]
        g = (sigmoid(Xb @ w) - yb)[:, None] * Xb
        if sigma is None:
            grad = g.mean(0)
        else:
            nr = np.linalg.norm(g, axis=1)
            g = g * np.minimum(1.0, CLIP / np.maximum(nr, 1e-12))[:, None]
            grad = (g.sum(0) + rng.normal(0, sigma * CLIP, g.shape[1])) / (q * n)
        w = w - LR * (grad + LAM * w + mu * (w - wt))
    return w

def federated(Xs, ys, T, eps, mu, rng):
    d = Xs[0].shape[1]; w = np.zeros(d); n = np.array([len(y) for y in ys]); K = len(ys)
    qs = np.minimum(1.0, BATCH / n); steps = np.maximum(1, np.round(n / BATCH).astype(int))
    sig = [None] * K if np.isinf(eps) else [calibrate(qs[k], int(steps[k]) * T, eps) for k in range(K)]
    for _ in range(T):
        ws = [local_epoch(w.copy(), Xs[k], ys[k], rng, w, mu, sig[k], int(steps[k]), qs[k]) for k in range(K)]
        w = sum(n[k] / n.sum() * ws[k] for k in range(K))
    return w

def bytes_total(K, d, T): return 2 * K * d * BYTES * T          # d already includes the bias term

def scores(w, X, y):
    p = sigmoid(X @ w)
    return dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p), brier=brier_score_loss(y, p))

def sk_fit(X, y):
    m = LogisticRegression(C=1 / (LAM * len(y)), max_iter=500).fit(X, y)
    return np.append(m.coef_[0], m.intercept_[0])

# ----------------------------- experiment driver -----------------------------------------
def run_seed(X, y, seed, args, rows, base):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    Xb = add_bias(X)
    scen = args.scenarios
    for sc in scen:
        rng_s = np.random.default_rng([seed, int(sc[1:])])
        parts = partition(y, tr, sc, rng_s, K=args.K)
        sites = []
        for p in parts:
            a, b = train_test_split(p, test_size=0.2, random_state=seed, stratify=y[p]) \
                if min(np.bincount(y[p], minlength=2)) >= 2 else train_test_split(p, test_size=0.2, random_state=seed)
            sites.append((a, b))
        Xs = [Xb[a] for a, _ in sites]; ys = [y[a] for a, _ in sites]
        tr_all = np.concatenate([a for a, _ in sites]); va_all = np.concatenate([b for _, b in sites])
        # baselines
        wc = sk_fit(Xb[tr_all][:, :-1], y[tr_all])
        c_te, c_va = scores(wc, Xb[te], y[te]), scores(wc, Xb[va_all], y[va_all])
        base.append(dict(seed=seed, scenario=sc, K=args.K, model="central", **c_te, val_auc=c_va["auc"]))
        loc = []
        for k, (a, _) in enumerate(sites):
            if len(np.unique(y[a])) < 2: continue
            wl = sk_fit(Xb[a][:, :-1], y[a]); s = scores(wl, Xb[te], y[te]); loc.append((len(a), s["auc"]))
        if loc:
            wts = np.array([l[0] for l in loc], float); au = np.array([l[1] for l in loc])
            base.append(dict(seed=seed, scenario=sc, K=args.K, model="local_mean", auc=float((wts * au).sum() / wts.sum())))
            base.append(dict(seed=seed, scenario=sc, K=args.K, model="local_best", auc=float(au.max())))
            base.append(dict(seed=seed, scenario=sc, K=args.K, model="local_worst", auc=float(au.min())))
        # pilot: choose mu on validation data, no noise, T=20
        best_mu, best_v = MU_GRID[0], -1
        for mu in MU_GRID:
            w = federated(Xs, ys, 20, np.inf, mu, np.random.default_rng([seed, 1]))
            v = scores(w, Xb[va_all], y[va_all])["auc"]
            if v > best_v: best_mu, best_v = mu, v
        for alg in ("FedAvg", "FedProx"):
            mu = 0.0 if alg == "FedAvg" else best_mu
            for eps in args.eps:
                for T in args.rounds:
                    w = federated(Xs, ys, T, eps, mu, np.random.default_rng([seed, T, int(eps * 10) if np.isfinite(eps) else 0, 7]))
                    te_s, va_s = scores(w, Xb[te], y[te]), scores(w, Xb[va_all], y[va_all])
                    rows.append(dict(seed=seed, scenario=sc, K=args.K, algorithm=alg, mu=mu,
                                     eps=eps, T=T, auc=te_s["auc"], ap=te_s["ap"], brier=te_s["brier"],
                                     val_auc=va_s["auc"], cent_auc=c_te["auc"], cent_val_auc=c_va["auc"],
                                     ratio=te_s["auc"] / c_te["auc"], val_ratio=va_s["auc"] / c_va["auc"],
                                     bytes=bytes_total(len(sites), Xb.shape[1], T), d=Xb.shape[1]))

def cmd_run(a):
    os.makedirs(a.out, exist_ok=True)
    X, y = synthetic() if a.synthetic else load_diabetes(a.data)
    print(f"data: {X.shape[0]} records, {X.shape[1]} features, positive rate {y.mean():.3f}")
    if a.quick: a.eps, a.rounds = [np.inf, 4, 1], [5, 20]
    else: a.eps, a.rounds = EPS_LEVELS, ROUNDS
    a.scenarios = list(SCENARIOS) if not a.only else a.only.split(",")
    rows, base = [], []
    t0 = time.time()
    for s in range(a.seed_start, a.seed_start + a.seeds):
        run_seed(X, y, s, a, rows, base)
        pd.DataFrame(rows).to_csv(f"{a.out}/runs.csv", index=False)
        pd.DataFrame(base).to_csv(f"{a.out}/baselines.csv", index=False)
        print(f"seed {s} done, {time.time()-t0:.0f}s", flush=True)
    json.dump(dict(n=int(len(y)), d=int(X.shape[1] + 1), positive_rate=float(y.mean()), seeds=a.seeds, K=a.K,
                   hyper=dict(lr=LR, lam=LAM, clip=CLIP, batch=BATCH, delta=DELTA)), open(f"{a.out}/meta.json", "w"), indent=1)

# ----------------------------- analysis --------------------------------------------------
def boot_ci(v, B=10000, seed=0):
    v = np.asarray(v, float); r = np.random.default_rng(seed)
    m = r.choice(v, (B, len(v))).mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

def fmt(v): m, lo, hi = boot_ci(v); return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

def cmd_analyse(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    import statsmodels.formula.api as smf
    from scipy.stats import wilcoxon
    R = pd.read_csv(f"{a.out}/runs.csv"); B = pd.read_csv(f"{a.out}/baselines.csv")
    os.makedirs(f"{a.out}/tables", exist_ok=True); os.makedirs(f"{a.out}/figures", exist_ok=True)
    meta = json.load(open(f"{a.out}/meta.json")); S = []
    R["eps_s"] = R["eps"].astype(str); main = R[R.K == meta["K"]]
    # Table 4.1 baselines
    t1 = B[B.K == meta["K"]].groupby(["scenario", "model"])["auc"].apply(fmt).unstack()
    t1.to_csv(f"{a.out}/tables/table_4_1_baselines.csv"); S.append("## Table 4.1 test ROC-AUC of baselines (mean [95% CI])\n" + t1.to_markdown())
    # Table 4.2 ratio R without DP, by rounds
    nd = main[np.isinf(main.eps)]
    t2 = nd.groupby(["scenario", "algorithm", "T"])["ratio"].apply(fmt).unstack()
    t2.to_csv(f"{a.out}/tables/table_4_2_ratio_no_dp.csv"); S.append("## Table 4.2 ratio R, no DP\n" + t2.to_markdown())
    # Table 4.3 ratio under DP (T = 20 and 100)
    for T in (20, 100):
        t = main[(main["T"] == T)].groupby(["scenario", "algorithm", "eps"])["ratio"].apply(fmt).unstack()
        t.to_csv(f"{a.out}/tables/table_4_3_ratio_dp_T{T}.csv"); S.append(f"## Table 4.3 ratio R under DP, T={T}\n" + t.to_markdown())
    # H1 rule
    h1 = []
    for sc in R.scenario.unique():
        d = main[(main.scenario == sc) & (main.algorithm == "FedProx") & np.isfinite(main.eps)]
        g = d.groupby(["eps", "T"])["val_ratio"].mean().reset_index()
        ok = g[g.val_ratio >= 0.95].sort_values(["eps", "T"])
        if ok.empty: h1.append(dict(scenario=sc, eps=None, T=None, val_ratio=None, test_ratio="", lower=None, H1="not supported (no config reaches 0.95 on validation)")); continue
        e, T = ok.iloc[0].eps, int(ok.iloc[0]["T"])
        v = d[(d.eps == e) & (d["T"] == T)]["ratio"]; m, lo, hi = boot_ci(v)
        h1.append(dict(scenario=sc, eps=e, T=T, val_ratio=round(ok.iloc[0].val_ratio, 3), test_ratio=f"{m:.3f} [{lo:.3f}, {hi:.3f}]",
                       lower=round(lo, 3), H1="supported" if lo >= 0.95 else "not supported"))
    h1 = pd.DataFrame(h1); h1.to_csv(f"{a.out}/tables/table_4_4_H1.csv", index=False)
    S.append("## Table 4.4 H1 decision (FedProx + DP)\n" + h1.to_markdown(index=False))
    # H2 regression
    reg = []
    dp = main[np.isfinite(main.eps)].copy(); dp["le"] = np.log2(dp.eps); dp["lT"] = np.log2(dp["T"]); dp["prox"] = (dp.algorithm == "FedProx").astype(int)
    for sc, d in dp.groupby("scenario"):
        m = smf.ols("auc ~ le + lT + prox", d).fit(cov_type="cluster", cov_kwds={"groups": d.seed})
        for term in ("le", "lT", "prox"):
            reg.append(dict(scenario=sc, term=term, coef=m.params[term], se=m.bse[term], p=m.pvalues[term]))
    reg = pd.DataFrame(reg).round(4); reg.to_csv(f"{a.out}/tables/table_4_5_regression.csv", index=False)
    S.append("## Table 4.5 clustered OLS of test AUC on log2(eps), log2(T), FedProx\n" + reg.to_markdown(index=False))
    # plateau rounds (no noise)
    pl = []
    for (sc, alg), d in nd.groupby(["scenario", "algorithm"]):
        m = d.groupby("T")["auc"].mean(); ref = m.loc[m.index.max()]
        pl.append(dict(scenario=sc, algorithm=alg, plateau_T=int(m[m >= ref - 0.005].index.min())))
    pl = pd.DataFrame(pl); pl.to_csv(f"{a.out}/tables/table_4_6_plateau.csv", index=False)
    S.append("## Table 4.6 plateau round (AUC within 0.005 of T=100, no DP)\n" + pl.to_markdown(index=False))
    # T* and bytes to target
    ts = []
    for (sc, alg, e), d in main.groupby(["scenario", "algorithm", "eps"]):
        m = d.groupby("T")["ratio"].mean(); hit = m[m >= 0.95]
        T = int(hit.index.min()) if len(hit) else None
        ts.append(dict(scenario=sc, algorithm=alg, eps=e, T_star=T, MB=(d[d["T"] == T]["bytes"].iloc[0] / 1e6 if T else None)))
    ts = pd.DataFrame(ts); ts.to_csv(f"{a.out}/tables/table_4_7_bytes_to_target.csv", index=False)
    S.append("## Table 4.7 rounds and megabytes to reach mean R >= 0.95\n" + ts.pivot_table(index=["scenario", "algorithm"], columns="eps", values="MB").round(2).to_markdown())
    # Wilcoxon FedAvg vs FedProx with Holm
    rows = []
    for (sc, e, T), d in main.groupby(["scenario", "eps", "T"]):
        p = d.pivot(index="seed", columns="algorithm", values="auc").dropna()
        if len(p) < 6 or np.allclose(p.FedProx, p.FedAvg): continue
        rows.append(dict(scenario=sc, eps=e, T=T, diff=(p.FedProx - p.FedAvg).mean(), p=wilcoxon(p.FedProx, p.FedAvg).pvalue))
    w = pd.DataFrame(rows)
    if len(w):
        w["p_holm"] = np.nan
        for sc, g in w.groupby("scenario"):
            o = g.p.sort_values().index; m = len(g); run = 0
            for i, ix in enumerate(o):
                run = max(run, min(1, (m - i) * w.loc[ix, "p"])); w.loc[ix, "p_holm"] = run
        w.round(4).to_csv(f"{a.out}/tables/table_4_8_fedavg_vs_fedprox.csv", index=False)
        S.append("## Table 4.8 FedProx minus FedAvg (Holm-adjusted); significant cells\n" +
                 w[w.p_holm < 0.05].round(4).to_markdown(index=False) + f"\n\n{(w.p_holm < 0.05).sum()} of {len(w)} cells significant")
    # RQ3 recommendation
    rec = []
    for sc in main.scenario.unique():
        g = main[(main.scenario == sc) & np.isfinite(main.eps)].groupby(["algorithm", "eps", "T"]).agg(
            ratio_lo=("ratio", lambda v: boot_ci(v)[1]), mb=("bytes", lambda v: v.iloc[0] / 1e6)).reset_index()
        q = g[g.ratio_lo >= 0.95].sort_values(["eps", "mb"])
        rec.append(q.iloc[0].to_dict() | {"scenario": sc} if len(q) else dict(scenario=sc, algorithm="none"))
    rec = pd.DataFrame(rec); rec.to_csv(f"{a.out}/tables/table_4_9_recommendation.csv", index=False)
    S.append("## Table 4.9 smallest eps (then fewest MB) with lower CI of R >= 0.95\n" + rec.to_markdown(index=False))
    # K=10 sensitivity
    if (R.K != meta["K"]).any():
        k10 = R[(R.K != meta["K"])].groupby(["algorithm", "eps", "T"])["ratio"].apply(fmt).unstack()
        k10.to_csv(f"{a.out}/tables/table_4_10_sensitivity_K10.csv"); S.append("## Table 4.10 K=10 sensitivity (S2)\n" + k10.to_markdown())
    # figures
    for sc, d in main.groupby("scenario"):
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        for alg, ls in (("FedAvg", "--"), ("FedProx", "-")):
            for e in sorted(d.eps.unique(), reverse=True):
                g = d[(d.algorithm == alg) & (d.eps == e)].groupby("T")["ratio"].mean()
                ax[0].plot(g.index, g.values, ls, marker="o", ms=3, label=f"{alg}, ε={e}")
        ax[0].axhline(.95, c="k", lw=.8); ax[0].set_xlabel("Rounds T"); ax[0].set_ylabel("Ratio R"); ax[0].set_title(f"{sc}: R against rounds")
        g = d[d.algorithm == "FedProx"].groupby(["eps", "T"])["ratio"].mean().unstack()
        ax[1].imshow(g.values, aspect="auto", cmap="viridis"); ax[1].set_xticks(range(len(g.columns)), g.columns); ax[1].set_yticks(range(len(g.index)), g.index)
        ax[1].set_xlabel("Rounds T"); ax[1].set_ylabel("ε"); ax[1].set_title("FedProx mean R")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]): ax[1].text(j, i, f"{g.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=7)
        ax[0].legend(fontsize=5, ncol=2); fig.tight_layout(); fig.savefig(f"{a.out}/figures/fig_{sc}.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for sc, d in main[main.algorithm == "FedProx"].groupby("scenario"):
        g = d[d["T"] == 20].groupby("eps")["ratio"].mean().replace([np.inf], np.nan)
        e = [x for x in g.index if np.isfinite(x)]; ax.plot(e, g.loc[e].values, marker="o", label=sc)
    ax.set_xscale("log", base=2); ax.axhline(.95, c="k", lw=.8); ax.set_xlabel("ε"); ax.set_ylabel("Ratio R (T=20)"); ax.legend(); fig.tight_layout()
    fig.savefig(f"{a.out}/figures/fig_eps_tradeoff.png", dpi=200); plt.close(fig)
    open(f"{a.out}/summary.md", "w").write(f"# Summary\n\nn={meta['n']}, d={meta['d']}, positive rate={meta['positive_rate']:.3f}, seeds={meta['seeds']}\n\n" + "\n\n".join(S))
    print("wrote", f"{a.out}/summary.md")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--data"); r.add_argument("--out", default="results"); r.add_argument("--seeds", type=int, default=20)
    r.add_argument("--synthetic", action="store_true"); r.add_argument("--quick", action="store_true"); r.add_argument("--K", type=int, default=5); r.add_argument("--seed-start", type=int, default=0, dest="seed_start")
    r.add_argument("--only", help="comma list of scenarios, e.g. S2 (use with --K 10 for the sensitivity run)")
    an = sp.add_parser("analyse"); an.add_argument("--out", default="results")
    a = ap.parse_args(); {"run": cmd_run, "analyse": cmd_analyse}[a.cmd](a)
