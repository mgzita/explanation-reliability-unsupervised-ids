import argparse, os
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

p = argparse.ArgumentParser()
p.add_argument("--tables", default=r"C:\MLProject\explainability\results\tables")
p.add_argument("--out", default="figures")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

d = pd.read_csv(os.path.join(a.tables, "rq3_per_model.csv"))
d = d[(d["k"] == 5) & (d["method"] == "shap")].copy()
ok = d["shap_valid"].astype(str).str.lower().isin(["true", "1", "1.0"])
d = d[ok & d["gap_shift"].notna() & d["auroc_full"].notna()]
d = d[d["family"].isin(["ae", "dae", "svdd"])]

DS = [("unsw", "UNSW-NB15"), ("smd", "SMD (Group 2)"), ("iec104", "IEC-104")]
CO = {"single": ("Single-A", "#0072B2"), "lodo3": ("Diverse", "#E69F00"), "indomain": ("In-domain", "#009E73")}
FM = {"ae": ("AE", "o"), "dae": ("DAE", "s"), "svdd": ("Deep SVDD", "^")}

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
for ax, (dk, dn) in zip(axs, DS):
    s = d[d["dataset"] == dk]
    for c, (cn, col) in CO.items():
        for f, (fn, mk) in FM.items():
            t = s[(s["cond"] == c) & (s["family"] == f)]
            ax.scatter(t["auroc_full"], t["gap_shift"], c=col, marker=mk, s=26,
                       edgecolor="white", linewidth=0.5, alpha=0.9)
    ax.axvline(0.5, color="0.6", lw=0.8, ls=":")
    ax.axhline(0, color="0.6", lw=0.8)
    if len(s) > 2:
        r = spearmanr(s["auroc_full"], s["gap_shift"])[0]
        ax.text(0.03, 0.95, f"Spearman {r:.2f}, n = {len(s)}", transform=ax.transAxes, va="top", fontsize=8)
    ax.set_title(dn, fontsize=10)
    ax.set_xlabel("Detection AUROC")
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Faithfulness gap, k = 5 (SHAP)")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=col, label=cn) for cn, col in CO.values()]
h += [Line2D([], [], marker=mk, ls="", color="0.35", label=fn) for fn, mk in FM.values()]
fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(a.out, "fig_scatter.pdf"))
print("wrote", os.path.join(a.out, "fig_scatter.pdf"), "points:", len(d))
