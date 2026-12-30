import sys, os
import pandas as pd, numpy as np
src = sys.argv[1] if len(sys.argv) > 1 else r"C:\MLProject\explainability\retrain\retrain_faith.csv"
out = sys.argv[2] if len(sys.argv) > 2 else r"C:\MLProject\explainability\results\tables\retrain_summary.csv"
d = pd.read_csv(src)
d["is_random"] = d["ranking"].str.startswith("random")
key = ["dataset", "cond", "family", "seed", "mode", "k"]
rnd = (d[d.is_random].groupby(key)["auroc_reduced"].agg(random_mean="mean", n_random="count").reset_index())
ex = d[~d.is_random].merge(rnd, on=key, how="inner")
ex["diff"] = ex["auroc_reduced"] - ex["random_mean"]
# expected direction: compr -> explainer set hurts more than random (diff < 0); suff -> explainer set keeps more (diff > 0)
ex["as_expected"] = np.where(ex["mode"] == "compr", ex["diff"] < 0, ex["diff"] > 0)
g = ex.groupby(["dataset", "cond", "family", "mode", "k", "ranking"])
s = g.agg(n_seeds=("seed", "nunique"), full=("auroc_full", "mean"), reduced=("auroc_reduced", "mean"),
          random=("random_mean", "mean"), n_random=("n_random", "mean"), diff=("diff", "mean"),
          diff_sd=("diff", "std"), seeds_as_expected=("as_expected", "sum")).reset_index()
s = s.round(3)
os.makedirs(os.path.dirname(out), exist_ok=True)
s.to_csv(out, index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(s.to_string(index=False))
print("\nwritten:", out)
