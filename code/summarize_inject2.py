import glob, os
import numpy as np, pandas as pd

EXPL = os.environ.get("EXPL_OVERRIDE", r"C:\MLProject\explainability")
T = os.path.join(EXPL, "results", "tables")
files = sorted(glob.glob(os.path.join(EXPL, "results", "inject2", "*.csv")))
D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
D = D[D["family"] != "flow"]
M = pd.read_csv(os.path.join(T, "models.csv"))[
    ["dataset", "cond", "family", "seed", "auroc", "shap_valid", "ig_valid"]]
D["chance"] = 3.0 / D["d"]
D["excess"] = D["top3"] - D["top3_clean"]
keys = ["dataset", "cond", "family", "seed", "method"]
P = D.groupby(keys).agg(top3=("top3", "mean"), placebo=("top3_clean", "mean"),
                        chg=("top3_chg", "mean"), chance=("chance", "mean"),
                        excess=("excess", "mean"), n_rows=("row", "size")).reset_index()
P = P.merge(M, on=["dataset", "cond", "family", "seed"], how="left")
P["valid"] = np.where(P["method"] == "shap", P["shap_valid"], P["ig_valid"]).astype(bool)
P.to_csv(os.path.join(T, "inject2_per_model.csv"), index=False)
V = P[P["valid"]]

g = V.groupby(["dataset", "cond", "family", "method"]).agg(
    n_models=("seed", "size"), top3=("top3", "mean"), placebo=("placebo", "mean"),
    chance=("chance", "mean"), excess=("excess", "mean"), excess_sd=("excess", "std"),
    chg=("chg", "mean"), auroc=("auroc", "mean")).reset_index()
g.to_csv(os.path.join(T, "inject2_by_family.csv"), index=False)

rng = np.random.default_rng(0)


def boot(sub, B=4000):
    # resample seeds within each family, then average the family means
    fams = [x["excess"].to_numpy() for _, x in sub.groupby("family")]
    out = [np.mean([rng.choice(a, len(a)).mean() for a in fams]) for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


rows = []
for (ds, cd, me), sub in V.groupby(["dataset", "cond", "method"]):
    lo, hi = boot(sub)
    rows.append(dict(dataset=ds, cond=cd, method=me, n_models=len(sub),
                     top3=sub["top3"].mean(), placebo=sub["placebo"].mean(),
                     chance=sub["chance"].mean(),
                     excess=sub.groupby("family")["excess"].mean().mean(),
                     excess_lo=lo, excess_hi=hi, chg=sub["chg"].mean(),
                     auroc=sub["auroc"].mean()))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(T, "inject2_summary.csv"), index=False)

dv = D.merge(P[keys + ["valid"]], on=keys)
dv = dv[dv["valid"]]
bd = dv.groupby(["dataset", "cond", "method", "delta"]).agg(
    top3=("top3", "mean"), placebo=("top3_clean", "mean"),
    excess=("excess", "mean")).reset_index()
bd.to_csv(os.path.join(T, "inject2_by_delta.csv"), index=False)

rs = []
for (ds, me), sub in V.groupby(["dataset", "method"]):
    r = sub["excess"].corr(sub["auroc"], method="spearman") if len(sub) > 2 else np.nan
    rs.append(dict(dataset=ds, method=me, n_models=len(sub), spearman_excess_vs_auroc=r))
R = pd.DataFrame(rs)
R.to_csv(os.path.join(T, "inject2_vs_auroc.csv"), index=False)

pd.set_option("display.width", 200)
print(f"{len(files)} files, families: {sorted(D['family'].unique())}, "
      f"{len(P)} model-method rows, {len(V)} valid")
print(S.round(3).to_string(index=False))
print(R.round(3).to_string(index=False))
print("tables written to", T)
