"""
analyze.py -- Step 4. All tables for the paper, from the files written by steps 1 to 3.

Statistics: the unit is the MODEL, never the explained row. Cells are summarized with a hierarchical bootstrap
(resample model families, then seeds within each family; 4000 draws) giving 95% intervals. In-domain vs cross-domain
differences use a permutation test across seeds with Benjamini-Hochberg correction (q values reported next to the
raw p values).

Validity (reported, never silently applied): a model-method pair is valid if it has no non-finite scores, IG
completeness error < 0.05, and the SHAP repeat-run rank correlation >= --rho-min (default 0.9).

    python analyze.py            -> <EXPL_ROOT>\\results\\tables\\*.csv
"""
import argparse, glob, itertools, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import p2common as c

ap = argparse.ArgumentParser()
ap.add_argument("--rho-min", type=float, default=0.9)
ap.add_argument("--ig-max", type=float, default=0.05)
ap.add_argument("--boot", type=int, default=4000)
A = ap.parse_args()
R = os.path.join(c.EXPL, "results"); T = os.path.join(R, "tables"); os.makedirs(T, exist_ok=True)
rng = np.random.default_rng(0)


def tag_parts(path):
    b = os.path.basename(path)[:-4]
    ds, cond, fam, seed = b.split("_")
    return ds, cond, fam, int(seed.replace("seed", ""))


def hboot(df, col, n=A.boot):
    """Mean and 95% interval; resample families, then seeds within family."""
    fams = {f: g[col].dropna().values for f, g in df.groupby("family")}
    fams = {f: v for f, v in fams.items() if len(v)}
    if not fams:
        return np.nan, np.nan, np.nan
    keys = list(fams); out = np.empty(n)
    for i in range(n):
        pick = rng.choice(len(keys), len(keys))
        out[i] = np.mean([rng.choice(fams[keys[j]], len(fams[keys[j]])).mean() for j in pick])
    return float(np.mean(np.concatenate(list(fams.values())))), *np.percentile(out, [2.5, 97.5])


def summarize(df, by, cols):
    rows = []
    for k, g in df.groupby(by):
        r = dict(zip(by, k if isinstance(k, tuple) else (k,))); r["n_models"] = g[["family", "seed"]].drop_duplicates().shape[0]
        for col in cols:
            m, lo, hi = hboot(g, col); r[col], r[col + "_lo"], r[col + "_hi"] = m, lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def bh(p):
    p = np.array(p, float); ok = ~np.isnan(p); q = np.full(len(p), np.nan); pp = p[ok]; o = np.argsort(pp); m = len(pp)
    v = np.minimum.accumulate((pp[o] * m / np.arange(1, m + 1))[::-1])[::-1]; x = np.empty(m); x[o] = np.minimum(v, 1); q[ok] = x
    return q


def gini(p):
    p = np.sort(p); n = len(p); return float((2 * np.arange(1, n + 1) - n - 1).dot(p) / (n * p.sum()))


def conc(v):
    p = np.abs(v) / max(np.abs(v).sum(), 1e-12); q = p[p > 0]; H = float(-(q * np.log(q)).sum()); d = len(p)
    return dict(gini=gini(p), entropy_c=1 - H / np.log(d), n_eff_frac=float(np.exp(H) / d), top3_share=float(np.sort(p)[-3:].sum()))


def top(v, k): return set(np.argsort(-v, kind="stable")[:k])
def jac(a, b): return len(a & b) / len(a | b)
def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b); return float(spearmanr(a[ok], b[ok]).correlation) if ok.sum() > 2 else np.nan


# ---------------------------------------------------------------- per-model table from the attribution files
M, vec, CON = [], {}, []
for f in sorted(glob.glob(os.path.join(c.EXPL, "attr", "*.npz"))):
    ds, cond, fam, seed = tag_parts(f); z = np.load(f, allow_pickle=True)
    if fam == "flow":
        continue
    base = dict(dataset=ds, cond=cond, family=fam, seed=seed)
    fin = int(z["nonfinite_scores"]) == 0
    ig_ok = fin and float(z["ig_completeness_err"]) < A.ig_max
    sh_ok = fin and float(z["shap_repeat_rho"]) >= A.rho_min
    row = dict(base, auroc=float(z["auroc_target"]), auprc=float(z["auprc_target"]) if "auprc_target" in z.files else np.nan,
               recall_at_5fpr=float(z["recall_at_5fpr"]) if "recall_at_5fpr" in z.files else np.nan,
               nonfinite=int(z["nonfinite_scores"]), shap_additivity_err=float(z["shap_additivity_err"]),
               shap_repeat_rho=float(z["shap_repeat_rho"]), ig_completeness_err=float(z["ig_completeness_err"]),
               shap_valid=sh_ok, ig_valid=ig_ok, pair_valid=sh_ok and ig_ok)
    M.append(row); vec[(ds, cond, fam, seed)] = (z["shap_mean_abs"], z["ig_mean_abs"], z["feature_names"])
    for m, v, ok in (("shap", z["shap_mean_abs"], sh_ok), ("ig", z["ig_mean_abs"], ig_ok)):
        CON.append(dict(base, method=m, valid=ok, **conc(v)))
M = pd.DataFrame(M)
if M.empty:
    raise SystemExit("no attribution files found; run explain_attr.py first")
M["auroc_bin"] = pd.cut(M.auroc, [-1, 0.5, 0.7, 2], labels=["below 0.5 (inverted)", "0.5 to 0.7", "0.7 and above"])
M.to_csv(os.path.join(T, "models.csv"), index=False)
print(f"{len(M)} models; valid pairs {int(M.pair_valid.sum())}; SHAP valid {int(M.shap_valid.sum())}; IG valid {int(M.ig_valid.sum())}")

# detector quality (Table: raw AUROC, AUPRC, recall at 5% FPR)
summarize(M, ["dataset", "cond"], ["auroc", "auprc", "recall_at_5fpr"]).to_csv(os.path.join(T, "detector_quality.csv"), index=False)
M.groupby(["dataset", "cond", "family"]).auroc.agg(["mean", "std", "min", "max", "count"]).reset_index().to_csv(
    os.path.join(T, "detector_auroc_by_family.csv"), index=False)

# ---------------------------------------------------------------- RQ1 consistency (SHAP vs IG, same model)
r1 = []
for (ds, cond, fam, seed), (s, i, _) in vec.items():
    r1.append(dict(dataset=ds, cond=cond, family=fam, seed=seed, spearman=rho(s, i),
                   jaccard_top3=jac(top(s, 3), top(i, 3)), jaccard_top5=jac(top(s, 5), top(i, 5))))
r1 = pd.DataFrame(r1).merge(M[["dataset", "cond", "family", "seed", "auroc", "auroc_bin", "pair_valid"]])
r1.to_csv(os.path.join(T, "rq1_per_model.csv"), index=False)
summarize(r1[r1.pair_valid], ["dataset", "cond"], ["spearman", "jaccard_top3", "jaccard_top5"]).to_csv(
    os.path.join(T, "rq1_summary.csv"), index=False)

# ---------------------------------------------------------------- RQ2 stability (same method, across seeds)
r2 = []
for (ds, cond, fam), g in M.groupby(["dataset", "cond", "family"]):
    for m, ix, vk in (("shap", 0, "shap_valid"), ("ig", 1, "ig_valid")):
        seeds = sorted(g[g[vk]].seed)
        pr = [(rho(vec[(ds, cond, fam, p)][ix], vec[(ds, cond, fam, q)][ix]),
               jac(top(vec[(ds, cond, fam, p)][ix], 5), top(vec[(ds, cond, fam, q)][ix], 5)))
              for p, q in itertools.combinations(seeds, 2)]
        if pr:
            r2.append(dict(dataset=ds, cond=cond, family=fam, method=m, n_seeds=len(seeds),
                           pair_spearman=np.nanmean([x[0] for x in pr]), pair_jaccard_top5=np.mean([x[1] for x in pr]),
                           mean_auroc=g.auroc.mean()))
r2 = pd.DataFrame(r2); r2.to_csv(os.path.join(T, "rq2_per_cell.csv"), index=False)
if len(r2):
    rows = []
    for k, g in r2.groupby(["dataset", "cond", "method"]):
        rows.append(dict(dataset=k[0], cond=k[1], method=k[2], n_cells=len(g), pair_spearman=g.pair_spearman.mean(),
                         pair_jaccard_top5=g.pair_jaccard_top5.mean()))
    pd.DataFrame(rows).to_csv(os.path.join(T, "rq2_summary.csv"), index=False)

# ---------------------------------------------------------------- RQ3 faithfulness
fa = sorted(glob.glob(os.path.join(R, "faith", "rq3_*.csv")))
if fa:
    F = pd.concat([pd.read_csv(f) for f in fa])
    F = F[F["family"] != "flow"]
    F["gap_shift"] = F.shift_top - F.shift_random; F["gap_d_auroc"] = F.d_auroc_top - F.d_auroc_random
    F["least_gap_shift"] = F.shift_least - F.shift_random
    F = F.merge(M[["dataset", "cond", "family", "seed", "auroc_bin", "shap_valid", "ig_valid"]])
    F["valid"] = np.where(F.method == "shap", F.shap_valid, F.ig_valid)
    F.to_csv(os.path.join(T, "rq3_per_model.csv"), index=False)
    summarize(F[F.valid], ["dataset", "cond", "method", "k"], ["shift_top", "shift_random", "shift_least", "gap_shift", "gap_d_auroc"]).to_csv(
        os.path.join(T, "rq3_summary.csv"), index=False)

# ---------------------------------------------------------------- RQ4 correctness: injection and reference agreement
inj = sorted(glob.glob(os.path.join(R, "inject", "*.csv")))
if inj:
    I = pd.concat([pd.read_csv(f) for f in inj])
    I = I.merge(M[["dataset", "cond", "family", "seed", "auroc_bin", "shap_valid", "ig_valid"]])
    I["valid"] = np.where(I.method == "shap", I.shap_valid, I.ig_valid)
    key = ["dataset", "cond", "family", "seed", "method", "delta", "auroc_bin"]
    pm = I.groupby(key, observed=True).agg(top3_all=("top3", "mean"), top1_all=("top1", "mean"), resp_share=("responsive", "mean"),
                                           d=("d", "first"), valid=("valid", "first"), n=("row", "count")).reset_index()
    pr = I[I.responsive == 1].groupby(key, observed=True).agg(top3_resp=("top3", "mean"), n_resp=("top3", "count")).reset_index()
    pm = pm.merge(pr, how="left", on=key); pm.loc[pm.n_resp < 10, "top3_resp"] = np.nan; pm["chance"] = 3 / pm.d
    pm.to_csv(os.path.join(T, "rq4_injection_per_model.csv"), index=False)
    summarize(pm[pm.valid], ["dataset", "cond", "method", "delta"], ["top3_all", "top3_resp", "resp_share", "chance"]).to_csv(
        os.path.join(T, "rq4_injection_summary.csv"), index=False)
ag = sorted(glob.glob(os.path.join(R, "faith", "agree_*.csv")))
if ag:
    G = pd.concat([pd.read_csv(f) for f in ag]).merge(M[["dataset", "cond", "family", "seed", "auroc_bin", "shap_valid", "ig_valid"]])
    G["valid"] = np.where(G.method == "shap", G.shap_valid, G.ig_valid)
    G.to_csv(os.path.join(T, "rq4_agreement_per_model.csv"), index=False)
    summarize(G[G.valid], ["dataset", "cond", "method", "reference"], ["spearman", "jaccard_top3", "jaccard_top5"]).to_csv(
        os.path.join(T, "rq4_agreement_summary.csv"), index=False)

# ---------------------------------------------------------------- concentration (the "concentrated vs diffuse" account)
C = pd.DataFrame(CON); C.to_csv(os.path.join(T, "concentration_per_model.csv"), index=False)
CV = C[C.valid]
summarize(CV, ["dataset", "cond", "method"], ["gini", "entropy_c", "n_eff_frac", "top3_share"]).to_csv(
    os.path.join(T, "concentration_summary.csv"), index=False)
tests = []
for (ds, fam, m), g in CV.groupby(["dataset", "family", "method"]):
    a = g[g.cond == "indomain"]
    for vs in ("single", "lodo3"):
        b = g[g.cond == vs]
        if len(a) < 3 or len(b) < 3:
            continue
        for meas in ("gini", "entropy_c", "n_eff_frac", "top3_share"):
            x, y = a[meas].values, b[meas].values; obs = x.mean() - y.mean(); pool = np.concatenate([x, y]); cnt = 0; N = 5000
            for _ in range(N):
                rng.shuffle(pool); cnt += abs(pool[:len(x)].mean() - pool[len(x):].mean()) >= abs(obs) - 1e-12
            tests.append(dict(dataset=ds, family=fam, method=m, vs=vs, measure=meas, indomain=x.mean(), cross=y.mean(),
                              diff=obs, p=(cnt + 1) / (N + 1)))
if tests:
    TT = pd.DataFrame(tests); TT["q"] = np.nan
    for meas, g in TT.groupby("measure"):
        TT.loc[g.index, "q"] = bh(g.p.values)
    TT.to_csv(os.path.join(T, "concentration_tests.csv"), index=False)

# ---------------------------------------------------------------- stratification by detector quality
rows = []
parts = [("rq1_spearman", r1[r1.pair_valid], "spearman", None)]
if fa:
    parts.append(("rq3_gap_shift_k5", F[(F.valid) & (F.k == 5)], "gap_shift", "method"))
if inj:
    parts.append(("rq4_top3_all_delta4", pm[(pm.valid) & (pm.delta == 4.0)], "top3_all", "method"))
for name, df, col, extra in parts:
    for k, g in df.groupby(["dataset", "auroc_bin"] + ([extra] if extra else []), observed=True):
        rows.append(dict(measure=name, **dict(zip(["dataset", "auroc_bin"] + ([extra] if extra else []), k)),
                         n=len(g), mean=g[col].mean(), sd=g[col].std()))
pd.DataFrame(rows).to_csv(os.path.join(T, "strata_by_detector_quality.csv"), index=False)
print("tables written to", T)
