"""
diag_inject.py -- diagnostic for the injection test. Reads the per-model CSVs only (no models, runs in seconds).

    python diag_inject.py --dataset iec104
Prints, per condition / method / delta: responsive share, median |score change|, top-3 over all rows and over
responsive rows. Then, at the largest delta, the same per injected feature (feat_name), so a feature whose
injection never moves the score, or whose attribution never wins, is visible.
"""
import argparse, glob, os
import pandas as pd
import p2common as c

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["unsw", "iec104", "smd"])
a = ap.parse_args()
d = os.path.join(c.EXPL, "results", "inject")
fs = glob.glob(os.path.join(d, f"{a.dataset}_*.csv"))
if not fs:
    raise SystemExit(f"no files for {a.dataset} in {d}")
I = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
I["adscore"] = I.dscore.abs()
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
g = I.groupby(["cond", "method", "delta"]).agg(
    resp_share=("responsive", "mean"), med_abs_dscore=("adscore", "median"), top3_all=("top3", "mean"),
    top3_resp=("top3", lambda s: s[I.loc[s.index, "responsive"] == 1].mean()), n_resp=("responsive", "sum"))
print("\n== by condition, method, delta"); print(g.round(3).to_string())
dm = I.delta.max(); H = I[I.delta == dm]
f = H.groupby(["cond", "feat_name"]).agg(resp_share=("responsive", "mean"), med_abs_dscore=("adscore", "median"),
                                          top3_shap=("top3", lambda s: s[H.loc[s.index, "method"] == "shap"].mean()),
                                          top3_ig=("top3", lambda s: s[H.loc[s.index, "method"] == "ig"].mean()))
print(f"\n== by injected feature at delta {dm}"); print(f.round(3).to_string())
fam = H.groupby(["cond", "family", "method"]).agg(resp_share=("responsive", "mean"), top3_all=("top3", "mean"))
print(f"\n== by family at delta {dm}"); print(fam.round(3).to_string())
