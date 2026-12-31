"""
make_assets.py: builds every table, figure and in-text number of the Paper 2 manuscript from the result tables.

    python make_assets.py                       (uses the default folders below)
    python make_assets.py --tables <folder> --out <folder>

Reads  <tables>\\*.csv  (written by analyze.py and summarize_inject2.py, plus retrain_summary.csv).
Writes <out>\\figures\\*.pdf, <out>\\generated\\*.tex, <out>\\generated\\numbers.tex.
Nothing in the manuscript is typed by hand from these results: tables and numbers come from here.
"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--tables", default=r"C:\MLProject\explainability\results\tables")
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
A = ap.parse_args()
T = A.tables
FIG = os.path.join(A.out, "figures"); GEN = os.path.join(A.out, "generated")
os.makedirs(FIG, exist_ok=True); os.makedirs(GEN, exist_ok=True)
WARN = []

# ------------------------------------------------------------------ names and style
DS = {"unsw": "UNSW-NB15", "smd": "SMD (Group 2)", "iec104": "IEC-104"}
DS_ORDER = ["unsw", "smd", "iec104"]
CD = {"single": "Single-A", "lodo3": "Diverse", "indomain": "In-domain"}
CD_ORDER = ["single", "lodo3", "indomain"]
FAM = {"ae": "AE", "dae": "DAE", "svdd": "Deep SVDD"}
FAM_ORDER = ["ae", "dae", "svdd"]
MET = {"shap": "SHAP", "ig": "IG"}
COL = {"single": "#0072B2", "lodo3": "#E69F00", "indomain": "#009E73"}
MK = {"single": "o", "lodo3": "s", "indomain": "^"}
KW = {1: "One", 3: "Three", 5: "Five", 10: "Ten"}
CAP = lambda s: s[0].upper() + s[1:]
DSN = {"unsw": "Unsw", "smd": "Smd", "iec104": "Iec"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.7, "grid.linewidth": 0.4, "grid.alpha": 0.35,
    "pdf.fonttype": 42, "figure.dpi": 120, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def read(name, required=True):
    p = os.path.join(T, name)
    if not os.path.exists(p):
        if required:
            sys.exit(f"missing table: {p}")
        WARN.append(f"missing {name}"); return None
    return pd.read_csv(p)


def f(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    s = f"{abs(x):.{nd}f}"
    return "$-$" + s if (x < 0 and float(s) != 0) else s


def ci(m, lo, hi, nd=2):
    return f"{f(m, nd)} [{f(lo, nd)}, {f(hi, nd)}]"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf")); plt.close(fig)


def write(name, text):
    with open(os.path.join(GEN, name), "w", encoding="utf-8") as fh:
        fh.write(text)


def tabular(colspec, header, rows, extra_rules=()):
    """booktabs body; rows is a list of lists of strings; None row inserts a midrule."""
    out = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        out.append("\\midrule" if r is None else " & ".join(r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


NUM = {}  # macro name -> value (string); letters only in names


def macro(name, val):
    NUM[name] = val


def cells(df):
    """iterate (ds, cond) in manuscript order that exist in df"""
    for ds in DS_ORDER:
        for cd in CD_ORDER:
            if ((df.dataset == ds) & (df.cond == cd)).any():
                yield ds, cd


# ------------------------------------------------------------------ load
M = read("models.csv")
M = M[M.family.isin(FAM_ORDER)]
RQ1 = read("rq1_summary.csv", False)
RQ2 = read("rq2_summary.csv", False)
P = read("rq3_summary.csv")
ST = read("strata_by_detector_quality.csv", False)
AG = read("rq4_agreement_summary.csv")
RT = read("retrain_summary.csv")
IS = read("inject2_summary.csv")
IF = read("inject2_by_family.csv", False)
IM = read("inject2_per_model.csv", False)
ID = read("inject2_by_delta.csv", False)
IR = read("inject2_vs_auroc.csv", False)

# ================================================================== validity (Table)
g = M.groupby(["dataset", "cond"]).agg(n=("seed", "size"), shap=("shap_valid", "sum"), ig=("ig_valid", "sum"),
                                       both=("pair_valid", "sum")).reset_index()
rows = []
for ds in DS_ORDER:
    for cd in CD_ORDER:
        r = g[(g.dataset == ds) & (g.cond == cd)]
        if len(r):
            r = r.iloc[0]
            rows.append([DS[ds], CD[cd], str(int(r.n)), str(int(r.shap)), str(int(r.ig)), str(int(r.both))])
rows.append(None)
rows.append(["All", "", str(len(M)), str(int(M.shap_valid.sum())), str(int(M.ig_valid.sum())), str(int(M.pair_valid.sum()))])
write("tab_validity.tex", tabular("llrrrr", ["Dataset", "Condition", "Models", "SHAP valid", "IG valid", "Both valid"], rows))
macro("nModels", str(len(M))); macro("nShapValid", str(int(M.shap_valid.sum())))
macro("nIgValid", str(int(M.ig_valid.sum()))); macro("nPairValid", str(int(M.pair_valid.sum())))
macro("nIgFail", str(int((~M.ig_valid).sum()))); macro("nShapFail", str(int((~M.shap_valid).sum())))
for ds in DS_ORDER:
    macro(f"n{DSN[ds]}Models", str(int((M.dataset == ds).sum())))
bad = M[~M.ig_valid]
macro("nIgFailAeDae", str(int(bad.family.isin(["ae", "dae"]).sum())))
macro("nIgFailUnsw", str(int((bad.dataset == "unsw").sum())))
rows = [[DS[r.dataset], CD[r.cond], FAM[r.family], str(r.seed), f(r.auroc, 3), f(r.ig_completeness_err, 3)]
        for r in bad.sort_values(["dataset", "cond", "family", "seed"]).itertuples()]
write("tab_igfail.tex", tabular("lllrrr", ["Dataset", "Condition", "Detector", "Seed", "AUROC", "IG completeness error"], rows)
      if rows else "\\emph{No model failed the IG check.}\n")

# ================================================================== detector AUROC (Table + Figure)
rows = []
for ds, cd in cells(M):
    r = [DS[ds], CD[cd]]
    for fam in FAM_ORDER:
        x = M[(M.dataset == ds) & (M.cond == cd) & (M.family == fam)].auroc
        r.append(f"{f(x.mean(), 2)}$\\pm${f(x.std(ddof=1), 2)}" if len(x) > 1 else f(x.mean(), 2))
    rows.append(r)
write("tab_auroc.tex", tabular("llccc", ["Dataset", "Condition"] + [FAM[x] for x in FAM_ORDER], rows))
for ds, cd in cells(M):
    x = M[(M.dataset == ds) & (M.cond == cd)].auroc
    macro(f"auroc{DSN[ds]}{CAP(CD[cd].replace('-', ''))}", f(x.mean(), 2))
    macro(f"aurocMin{DSN[ds]}{CAP(CD[cd].replace('-', ''))}", f(x.min(), 2))
    macro(f"aurocMax{DSN[ds]}{CAP(CD[cd].replace('-', ''))}", f(x.max(), 2))
macro("nInverted", str(int((M.auroc < 0.5).sum()))); macro("nBelowSeven", str(int((M.auroc < 0.7).sum())))

fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
rng = np.random.default_rng(0)
for ax, ds in zip(axs, DS_ORDER):
    for i, fam in enumerate(FAM_ORDER):
        for j, cd in enumerate(CD_ORDER):
            x = M[(M.dataset == ds) & (M.cond == cd) & (M.family == fam)].auroc.values
            if not len(x):
                continue
            pos = i + (j - 1) * 0.26
            ax.scatter(pos + rng.uniform(-0.05, 0.05, len(x)), x, s=9, color=COL[cd], alpha=0.55, marker=MK[cd], linewidths=0)
            ax.hlines(x.mean(), pos - 0.11, pos + 0.11, color=COL[cd], lw=1.8)
    ax.axhline(0.5, color="0.35", lw=0.7, ls="--")
    ax.set_xticks(range(3)); ax.set_xticklabels([FAM[x] for x in FAM_ORDER]); ax.set_title(DS[ds]); ax.set_ylim(-0.02, 1.02)
    ax.grid(axis="y")
axs[0].set_ylabel("Detection AUROC")
h_ = [axs[2].scatter([], [], color=COL[cd], marker=MK[cd], s=14, label=CD[cd] + (" (cross-domain)" if cd != "indomain" else "")) for cd in CD_ORDER]
fig.tight_layout()
fig.legend(handles=h_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
save(fig, "fig_auroc")

# ================================================================== consistency and stability (Table)
if RQ1 is not None and RQ2 is not None:
    rows = []
    for ds, cd in cells(RQ1):
        r1 = RQ1[(RQ1.dataset == ds) & (RQ1.cond == cd)].iloc[0]
        r = [DS[ds], CD[cd], str(int(r1.n_models)), ci(r1.spearman, r1.spearman_lo, r1.spearman_hi),
             f(r1.jaccard_top5, 2), f(r1.jaccard_top3, 2)]
        for m in ("shap", "ig"):
            q = RQ2[(RQ2.dataset == ds) & (RQ2.cond == cd) & (RQ2.method == m)]
            r.append(f(q.pair_spearman.iloc[0], 2) if len(q) else "n/a")
        for m in ("shap", "ig"):
            q = RQ2[(RQ2.dataset == ds) & (RQ2.cond == cd) & (RQ2.method == m)]
            r.append(f(q.pair_jaccard_top5.iloc[0], 2) if len(q) else "n/a")
        rows.append(r)
        macro(f"cons{DSN[ds]}{CAP(CD[cd].replace('-', ''))}", f(r1.spearman, 2))
        macro(f"consJFive{DSN[ds]}{CAP(CD[cd].replace('-', ''))}", f(r1.jaccard_top5, 2))
        for m in ("shap", "ig"):
            q = RQ2[(RQ2.dataset == ds) & (RQ2.cond == cd) & (RQ2.method == m)]
            if len(q):
                macro(f"stab{CAP(m)}{DSN[ds]}{CAP(CD[cd].replace('-', ''))}", f(q.pair_spearman.iloc[0], 2))
    write("tab_consistency.tex", tabular(
        "llrccccccc", ["Dataset", "Condition", "$n$", "Spearman [95\\% CI]", "J@5", "J@3",
                        "Stab.\\ SHAP", "Stab.\\ IG", "Stab.\\ J@5 SHAP", "Stab.\\ J@5 IG"], rows))
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4))
    xs = np.arange(len(DS_ORDER))
    for ax, ttl in zip(axs, ["(a) SHAP vs IG, Spearman", "(b) SHAP vs IG, top-5 Jaccard", "(c) Seed stability, Spearman"]):
        ax.set_title(ttl, fontsize=8.5)
    for j, cd in enumerate(CD_ORDER):
        for i, ds in enumerate(DS_ORDER):
            q = RQ1[(RQ1.dataset == ds) & (RQ1.cond == cd)]
            pos = i + (j - 1) * 0.22
            if len(q):
                q = q.iloc[0]
                axs[0].errorbar(pos, q.spearman, yerr=[[q.spearman - q.spearman_lo], [q.spearman_hi - q.spearman]],
                                fmt=MK[cd], color=COL[cd], ms=4, capsize=2, lw=1)
                axs[1].errorbar(pos, q.jaccard_top5, yerr=[[q.jaccard_top5 - q.jaccard_top5_lo], [q.jaccard_top5_hi - q.jaccard_top5]],
                                fmt=MK[cd], color=COL[cd], ms=4, capsize=2, lw=1)
            for m, mf in (("shap", None), ("ig", "none")):
                s = RQ2[(RQ2.dataset == ds) & (RQ2.cond == cd) & (RQ2.method == m)]
                if len(s):
                    axs[2].plot(pos + (0.05 if m == "ig" else -0.05), s.pair_spearman.iloc[0], MK[cd], color=COL[cd],
                                ms=4, mfc=("white" if m == "ig" else COL[cd]), lw=0)
    for ax in axs:
        ax.set_xticks(xs); ax.set_xticklabels([DS[d].split(" ")[0] for d in DS_ORDER]); ax.grid(axis="y"); ax.set_ylim(0, 1.02)
    from matplotlib.lines import Line2D
    h_ = [Line2D([], [], marker=MK[cd], color=COL[cd], ls="", ms=4, label=CD[cd]) for cd in CD_ORDER]
    h_ += [Line2D([], [], marker="o", color="0.35", ls="", ms=4, label="SHAP (filled)"),
           Line2D([], [], marker="o", mfc="white", color="0.35", ls="", ms=4, label="IG (open)")]
    fig.tight_layout()
    fig.legend(handles=h_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False)
    save(fig, "fig_consistency")
else:
    WARN.append("rq1_summary or rq2_summary missing: consistency table and figure not built")
    write("tab_consistency.tex", "\\emph{Consistency table not available.}\n")

# ================================================================== permutation faithfulness
P = P[P.method.isin(["shap", "ig"])]


def prow(ds, cd, m, k):
    q = P[(P.dataset == ds) & (P.cond == cd) & (P.method == m) & (P.k == k)]
    return q.iloc[0] if len(q) else None


rows = []
for ds, cd in cells(P):
    s, i = prow(ds, cd, "shap", 5), prow(ds, cd, "ig", 5)
    if s is None:
        continue
    r = [DS[ds], CD[cd], str(int(s.n_models)), f(s.shift_top), f(s.shift_random), f(s.shift_least),
         ci(s.gap_shift, s.gap_shift_lo, s.gap_shift_hi),
         ci(i.gap_shift, i.gap_shift_lo, i.gap_shift_hi) if i is not None else "n/a"]
    rows.append(r)
write("tab_perm.tex", tabular("llrcccll", ["Dataset", "Condition", "$n$", "Top-5", "Random-5", "Least-5",
                                           "SHAP gap [95\\% CI]", "IG gap [95\\% CI]"], rows))
rows = []
for ds, cd in cells(P):
    r = [DS[ds], CD[cd]]
    for m in ("shap", "ig"):
        for k in (1, 3, 5, 10):
            q = prow(ds, cd, m, k)
            r.append(f(q.gap_shift) if q is not None else "n/a")
    rows.append(r)
write("tab_perm_k.tex", tabular("llcccccccc", ["Dataset", "Condition", "S1", "S3", "S5", "S10", "I1", "I3", "I5", "I10"], rows))
for ds, cd in cells(P):
    for m in ("shap", "ig"):
        for k in (1, 3, 5, 10):
            q = prow(ds, cd, m, k)
            if q is None:
                continue
            base = f"perm{{}}{DSN[ds]}{CAP(CD[cd].replace('-', ''))}{CAP(m)}{KW[k]}"
            macro(base.format("Gap"), f(q.gap_shift)); macro(base.format("GapLo"), f(q.gap_shift_lo))
            macro(base.format("GapHi"), f(q.gap_shift_hi)); macro(base.format("Top"), f(q.shift_top))
            macro(base.format("Rand"), f(q.shift_random)); macro(base.format("Least"), f(q.shift_least))
            macro(base.format("GapCI"), ci(q.gap_shift, q.gap_shift_lo, q.gap_shift_hi))

fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.5))
for c, ds in enumerate(DS_ORDER):
    ax = axs[0, c]; conds = [cd for cd in CD_ORDER if prow(ds, cd, "shap", 5) is not None]
    w = 0.26
    for j, cd in enumerate(conds):
        q = prow(ds, cd, "shap", 5)
        for t, (v, lo, hi, hatch) in enumerate([(q.shift_top, q.shift_top_lo, q.shift_top_hi, None),
                                               (q.shift_random, q.shift_random_lo, q.shift_random_hi, "////"),
                                               (q.shift_least, q.shift_least_lo, q.shift_least_hi, "....")]):
            ax.bar(t + (j - (len(conds) - 1) / 2) * w, v, w * 0.92, color=COL[cd], hatch=hatch, edgecolor="white" if hatch is None else "0.15",
                   lw=0.4, yerr=[[v - lo], [hi - v]], error_kw=dict(lw=0.7, capsize=1.5))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Top-5", "Random-5", "Least-5"]); ax.set_ylim(0, 1.05)
    ax.set_title(DS[ds]); ax.grid(axis="y")
    if c == 0:
        ax.set_ylabel("Score shift, $1-\\rho$ (SHAP)")
    ax = axs[1, c]
    for cd in CD_ORDER:
        ks, g_, lo_, hi_, gi = [], [], [], [], []
        for k in (1, 3, 5, 10):
            q = prow(ds, cd, "shap", k)
            if q is not None:
                ks.append(k); g_.append(q.gap_shift); lo_.append(q.gap_shift_lo); hi_.append(q.gap_shift_hi)
                qi = prow(ds, cd, "ig", k); gi.append(qi.gap_shift if qi is not None else np.nan)
        if ks:
            x = np.arange(len(ks))
            ax.fill_between(x, lo_, hi_, color=COL[cd], alpha=0.16, lw=0)
            ax.plot(x, g_, MK[cd] + "-", color=COL[cd], ms=4, lw=1.2, label=CD[cd])
            ax.plot(x, gi, MK[cd] + "--", color=COL[cd], ms=3.5, lw=0.9, mfc="white")
            ax.set_xticks(x); ax.set_xticklabels([str(k) for k in ks])
    ax.axhline(0, color="0.3", lw=0.6); ax.set_xlabel("$k$ (features permuted)"); ax.grid(axis="y")
    if c == 0:
        ax.set_ylabel("Faithfulness gap")
h = [plt.Line2D([], [], color=COL[cd], marker=MK[cd], ms=4, lw=1.2, label=CD[cd]) for cd in CD_ORDER]
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False)
save(fig, "fig_perm")

# stratification by detection performance
if ST is not None:
    S = ST[ST.measure == "rq3_gap_shift_k5"].copy()
    if len(S):
        S = S[S.method == "shap"]
        bins = ["below 0.5 (inverted)", "0.5 to 0.7", "0.7 and above"]
        rows = []
        for ds in DS_ORDER:
            r = [DS[ds]]
            for b in bins:
                q = S[(S.dataset == ds) & (S.auroc_bin == b)]
                r.append(f"{f(q['mean'].iloc[0])} ({int(q.n.iloc[0])})" if len(q) else "n/a")
                if len(q):
                    macro(f"strata{DSN[ds]}{['Inv', 'Mid', 'Hi'][bins.index(b)]}", f(q["mean"].iloc[0]))
            rows.append(r)
        write("tab_strata.tex", tabular("lccc", ["Dataset", "AUROC $<0.5$", "AUROC 0.5 to 0.7", "AUROC $\\geq 0.7$"], rows))
    else:
        WARN.append("strata: no rq3_gap_shift_k5 rows"); write("tab_strata.tex", "\\emph{Not available.}\n")
else:
    write("tab_strata.tex", "\\emph{Not available.}\n")

# ================================================================== retraining
RT = RT[RT.family.isin(FAM_ORDER)]
main_rt = RT[(RT.cond == "indomain") & (RT.k == 5)]
rows = []
for ds in DS_ORDER:
    for fam in FAM_ORDER:
        for mode in ("compr", "suff"):
            q = main_rt[(main_rt.dataset == ds) & (main_rt.family == fam) & (main_rt["mode"] == mode)]
            if not len(q):
                continue
            sh, ig_ = q[q.ranking == "shap"], q[q.ranking == "ig"]
            full = q.full.iloc[0]; rnd = q.random.iloc[0]; nr = int(q.n_random.iloc[0])
            cellf = lambda z: (f"{f(z['diff'].iloc[0], 3)} ({f(z.diff_sd.iloc[0], 3)}), {int(z.seeds_as_expected.iloc[0])}/{int(z.n_seeds.iloc[0])}"
                               if len(z) else "n/a")
            rows.append([DS[ds], FAM[fam], "Remove top-5" if mode == "compr" else "Keep top-5 only", f(full, 3), f(rnd, 3),
                         str(nr), cellf(sh), cellf(ig_)])
            for m, z in (("shap", sh), ("ig", ig_)):
                if len(z):
                    base = f"retr{DSN[ds]}{CAP(fam)}{CAP(mode)}{CAP(m)}"
                    macro(base + "Diff", f(z["diff"].iloc[0], 3)); macro(base + "Sd", f(z.diff_sd.iloc[0], 3))
                    macro(base + "Seeds", f"{int(z.seeds_as_expected.iloc[0])} of {int(z.n_seeds.iloc[0])}")
                    macro(base + "Red", f(z.reduced.iloc[0], 3))
            macro(f"retr{DSN[ds]}{CAP(fam)}{CAP(mode)}Rand", f(rnd, 3)); macro(f"retr{DSN[ds]}{CAP(fam)}Full", f(full, 3))
write("tab_retrain.tex", tabular("lllcccll", ["Dataset", "Detector", "Test", "Full", "Random", "Draws",
                                              "SHAP: diff (SD), seeds", "IG: diff (SD), seeds"], rows))
other = RT[~((RT.cond == "indomain") & (RT.k == 5))]
rows = []
for r in other.sort_values(["dataset", "cond", "family", "mode", "k", "ranking"]).itertuples():
    rows.append([DS[r.dataset], CD[r.cond], FAM[r.family], "Remove" if r.mode == "compr" else "Keep", str(int(r.k)),
                 MET.get(r.ranking, r.ranking), str(int(r.n_seeds)), f(r.full, 3), f(r.reduced, 3), f(r.random, 3), f(r.diff, 3)])
write("tab_retrain_cross.tex", tabular("lllllcrcccc", ["Dataset", "Condition", "Detector", "Test", "$k$", "Method",
                                                                       "Seeds", "Full", "Reduced", "Random", "Diff."], rows)
      if rows else "\\emph{None.}\n")

# retraining figure
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
labels = [(ds, fam) for ds in ("unsw", "smd") for fam in FAM_ORDER]
for ax, mode, ttl in zip(axs, ("compr", "suff"), ("(a) Remove the top-5 features", "(b) Keep only the top-5 features")):
    for yi, (ds, fam) in enumerate(labels):
        for m, off, mf in (("shap", -0.12, True), ("ig", 0.12, False)):
            q = main_rt[(main_rt.dataset == ds) & (main_rt.family == fam) & (main_rt["mode"] == mode) & (main_rt.ranking == m)]
            if len(q):
                q = q.iloc[0]
                ax.errorbar(q["diff"], yi + off, xerr=q.diff_sd, fmt="o", color="#0072B2" if m == "shap" else "#D55E00", ms=4.5,
                            mfc=("#0072B2" if m == "shap" else "white"), mec=("#0072B2" if m == "shap" else "#D55E00"), lw=0.9, capsize=1.5)
    ax.axvline(0, color="0.3", lw=0.7); ax.set_title(ttl, fontsize=8.5); ax.grid(axis="x")
    ax.set_xlabel("Reduced minus random-ranking AUROC"); ax.xaxis.set_major_locator(plt.MaxNLocator(5))
ax = axs[0]
ax.set_yticks(range(len(labels))); ax.set_yticklabels([f"{DS[d].split(' ')[0]} {FAM[f_]}" for d, f_ in labels]); ax.invert_yaxis()
axs[1].plot([], [], "o", color="#0072B2", label="SHAP ranking", ms=4.5); axs[1].plot([], [], "o", color="#D55E00", mfc="white", label="IG ranking", ms=4.5)
axs[1].legend(frameon=False, loc="lower right", fontsize=7)
fig.tight_layout(); save(fig, "fig_retrain")

# ================================================================== injection
IS = IS[IS.dataset.isin(DS_ORDER)]
rows = []
for ds, cd in cells(IS):
    s = IS[(IS.dataset == ds) & (IS.cond == cd) & (IS.method == "shap")]
    i = IS[(IS.dataset == ds) & (IS.cond == cd) & (IS.method == "ig")]
    if not len(s):
        continue
    s = s.iloc[0]; i = i.iloc[0] if len(i) else None
    d_ = int(round(3 / s.chance)); macro(f"dim{DSN[ds]}{CAP(CD[cd].replace('-', ''))}", str(d_))
    rows.append([DS[ds], CD[cd], str(d_), f(s.chance), f(s.top3), f(s.placebo), ci(s.excess, s.excess_lo, s.excess_hi),
                 f(i.top3) if i is not None else "n/a", f(i.placebo) if i is not None else "n/a",
                 ci(i.excess, i.excess_lo, i.excess_hi) if i is not None else "n/a"])
    for m, z in (("shap", s), ("ig", i)):
        if z is None:
            continue
        b = f"inj{DSN[ds]}{CAP(CD[cd].replace('-', ''))}{CAP(m)}"
        macro(b + "Excess", f(z.excess)); macro(b + "Lo", f(z.excess_lo)); macro(b + "Hi", f(z.excess_hi))
        macro(b + "Top", f(z.top3)); macro(b + "Plac", f(z.placebo)); macro(b + "Chance", f(z.chance)); macro(b + "Chg", f(z.chg))
        macro(b + "CI", ci(z.excess, z.excess_lo, z.excess_hi))
write("tab_inject.tex", tabular("llrccccccc", ["Dataset", "Condition", "$d$", "Chance", "SHAP hit", "SHAP placebo",
                                                                    "SHAP excess [95\\% CI]", "IG hit", "IG placebo",
                                                                    "IG excess [95\\% CI]"], rows))
if IF is not None:
    rows = []
    for ds, cd in cells(IF):
        for fam in FAM_ORDER:
            s = IF[(IF.dataset == ds) & (IF.cond == cd) & (IF.family == fam) & (IF.method == "shap")]
            i = IF[(IF.dataset == ds) & (IF.cond == cd) & (IF.family == fam) & (IF.method == "ig")]
            if len(s):
                rows.append([DS[ds], CD[cd], FAM[fam], f(s.auroc.iloc[0], 2), str(int(s.n_models.iloc[0])), f(s.excess.iloc[0]),
                             str(int(i.n_models.iloc[0])) if len(i) else "n/a", f(i.excess.iloc[0]) if len(i) else "n/a"])
    write("tab_inject_family.tex", tabular("lllcrcrc", ["Dataset", "Condition", "Detector", "AUROC", "$n$ SHAP", "SHAP excess",
                                                       "$n$ IG", "IG excess"], rows))
if IR is not None:
    for r in IR.itertuples():
        macro(f"injRho{DSN[r.dataset]}{CAP(r.method)}", f(r.spearman_excess_vs_auroc, 2))
    rows = [[DS[r.dataset], MET[r.method], str(int(r.n_models)), f(r.spearman_excess_vs_auroc, 2)] for r in IR.itertuples()]
    write("tab_inject_rho.tex", tabular("llrc", ["Dataset", "Method", "Models", "Spearman, excess vs AUROC"], rows))

DCOL = {"unsw": "#0072B2", "smd": "#D55E00", "iec104": "#009E73"}
DMK = {"unsw": "o", "smd": "s", "iec104": "^"}
LST = {"single": "-", "lodo3": "--", "indomain": ":"}
fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axs[0]
labs = []
for yi, (ds, cd) in enumerate(cells(IS)):
    labs.append(f"{DS[ds].split(' ')[0]} {CD[cd]}")
    for m, off, mfc in (("shap", -0.13, True), ("ig", 0.13, False)):
        z = IS[(IS.dataset == ds) & (IS.cond == cd) & (IS.method == m)]
        if len(z):
            z = z.iloc[0]
            ax.errorbar(z.excess, yi + off, xerr=[[z.excess - z.excess_lo], [z.excess_hi - z.excess]], fmt=DMK[ds], color=DCOL[ds], ms=4.5,
                        mfc=(DCOL[ds] if mfc else "white"), lw=0.9, capsize=1.5)
ax.axvline(0, color="0.3", lw=0.7); ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=7); ax.invert_yaxis()
ax.set_xlabel("Excess over placebo"); ax.set_title("(a) Top-3 excess", fontsize=8.5); ax.grid(axis="x")
if IM is not None:
    V = IM[IM.valid & (IM.method == "shap")]
    for ds in DS_ORDER:
        z = V[V.dataset == ds]
        axs[1].scatter(z.auroc, z.excess, s=9, color=DCOL[ds], marker=DMK[ds], alpha=0.7, linewidths=0)
    axs[1].axvline(0.5, color="0.5", lw=0.6, ls="--"); axs[1].axhline(0, color="0.3", lw=0.6)
    axs[1].set_xlabel("Detection AUROC"); axs[1].set_ylabel("Excess (SHAP)"); axs[1].set_title("(b) Excess vs AUROC", fontsize=8.5); axs[1].grid()
if ID is not None:
    for ds, cd in cells(ID):
        z = ID[(ID.dataset == ds) & (ID.cond == cd) & (ID.method == "shap")].sort_values("delta")
        if len(z):
            axs[2].plot(z.delta, z.excess, DMK[ds] + LST[cd], color=DCOL[ds], ms=3, lw=0.9)
    axs[2].axhline(0, color="0.3", lw=0.6); axs[2].set_xlabel("Shift (benign SD)"); axs[2].set_title("(c) Excess vs shift", fontsize=8.5); axs[2].grid()
h = [plt.Line2D([], [], color=DCOL[d], marker=DMK[d], ls="", ms=4.5, label=DS[d].split(" ")[0]) for d in DS_ORDER]
h += [plt.Line2D([], [], color="0.2", marker="o", ls="", ms=4.5, label="SHAP (filled)"),
      plt.Line2D([], [], color="0.2", marker="o", mfc="white", ls="", ms=4.5, label="IG (open)")]
h += [plt.Line2D([], [], color="0.2", ls=LST[c], lw=1, label=CD[c] + " (c)") for c in CD_ORDER]
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.legend(handles=h, loc="lower center", ncol=8, frameon=False, fontsize=7, columnspacing=1.0, handletextpad=0.3)
save(fig, "fig_inject")


# ================================================================== agreement with permutation importance and label reference
rows = []
for ds, cd in cells(AG):
    def g_(ref, m):
        q = AG[(AG.dataset == ds) & (AG.cond == cd) & (AG.reference == ref) & (AG.method == m)]
        return q.iloc[0] if len(q) else None
    ps, pi, ls_, li = g_("perm", "shap"), g_("perm", "ig"), g_("label", "shap"), g_("label", "ig")
    rows.append([DS[ds], CD[cd], str(int(ls_.n_models)) if ls_ is not None else "n/a",
                 f(ps.spearman) if ps is not None else "n/a", f(pi.spearman) if pi is not None else "n/a",
                 ci(ls_.spearman, ls_.spearman_lo, ls_.spearman_hi) if ls_ is not None else "n/a",
                 ci(li.spearman, li.spearman_lo, li.spearman_hi) if li is not None else "n/a",
                 f(ls_.jaccard_top3) if ls_ is not None else "n/a"])
    for ref, nm in (("perm", "Perm"), ("label", "Lab")):
        for m in ("shap", "ig"):
            z = g_(ref, m)
            if z is not None:
                b = f"agr{nm}{DSN[ds]}{CAP(CD[cd].replace('-', ''))}{CAP(m)}"
                macro(b + "Sp", f(z.spearman)); macro(b + "Lo", f(z.spearman_lo)); macro(b + "Hi", f(z.spearman_hi))
                macro(b + "JThree", f(z.jaccard_top3)); macro(b + "CI", ci(z.spearman, z.spearman_lo, z.spearman_hi))
write("tab_agree.tex", tabular("llrccllc", ["Dataset", "Condition", "$n$", "Perm.\\ SHAP", "Perm.\\ IG", "Reference SHAP [95\\% CI]",
                                            "Reference IG [95\\% CI]", "J@3 ref.\\ SHAP"], rows))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
for ax, ref, ttl in zip(axs, ("perm", "label"), ("(a) vs permutation importance", "(b) vs label-based reference")):
    for yi, (ds, cd) in enumerate(cells(AG)):
        for m, off in (("shap", -0.13), ("ig", 0.13)):
            q = AG[(AG.dataset == ds) & (AG.cond == cd) & (AG.reference == ref) & (AG.method == m)]
            if len(q):
                q = q.iloc[0]
                ax.errorbar(q.spearman, yi + off, xerr=[[q.spearman - q.spearman_lo], [q.spearman_hi - q.spearman]], fmt=MK[cd],
                            color=COL[cd], ms=4.5, mfc=(COL[cd] if m == "shap" else "white"), lw=0.9, capsize=1.5)
    ax.axvline(0, color="0.3", lw=0.7); ax.set_title(ttl, fontsize=8.5); ax.set_xlabel("Spearman correlation"); ax.grid(axis="x")
labs = [f"{DS[d].split(' ')[0]} {CD[c]}" for d, c in cells(AG)]
axs[0].set_yticks(range(len(labs))); axs[0].set_yticklabels(labs, fontsize=7); axs[0].invert_yaxis()
axs[1].set_yticks(range(len(labs))); axs[1].set_yticklabels([]); axs[1].invert_yaxis()
from matplotlib.lines import Line2D
h_ = [Line2D([], [], marker="o", color="0.35", ls="", ms=4.5, label="SHAP (filled)"),
      Line2D([], [], marker="o", mfc="white", color="0.35", ls="", ms=4.5, label="IG (open)")]
fig.tight_layout()
fig.legend(handles=h_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=7.5)
save(fig, "fig_agree")

# ================================================================== numbers and report
body = ["% generated by make_assets.py; do not edit"]
for k in sorted(NUM):
    body.append(f"\\newcommand{{\\{k}}}{{{NUM[k]}}}")
write("numbers.tex", "\n".join(body) + "\n")
KEYS = ["nIgFail", "consUnswSingleA", "consUnswDiverse", "consUnswIndomain", "consSmdSingleA", "consSmdDiverse", "consSmdIndomain", "consIecSingleA", "consIecDiverse",
        "consJFiveUnswSingleA", "consJFiveUnswDiverse", "consJFiveUnswIndomain",
        "stabShapUnswSingleA", "stabShapUnswIndomain", "stabIgUnswSingleA", "stabIgUnswIndomain",
        "permGapUnswSingleAShapFive", "permGapUnswDiverseShapFive", "permGapUnswIndomainShapFive", "permGapUnswIndomainShapOne",
        "permGapSmdSingleAShapFive", "permGapSmdDiverseShapFive", "permGapSmdIndomainShapFive", "permGapSmdIndomainShapOne",
        "permGapIecSingleAShapFive", "permGapIecDiverseShapFive", "permTopUnswIndomainShapFive", "permRandUnswIndomainShapFive",
        "permRandUnswSingleAShapFive", "permLeastUnswSingleAShapFive", "permGapUnswSingleAIgFive", "permGapUnswIndomainIgFive",
        "strataUnswInv", "strataUnswMid", "strataUnswHi", "strataSmdInv", "strataSmdMid", "strataSmdHi"]
print("KEY NUMBERS")
for k in KEYS:
    print(f"  {k} = {NUM.get(k, 'MISSING')}")
print(f"wrote {len(NUM)} numbers, tables in {GEN}, figures in {FIG}")
for w in WARN:
    print("WARNING:", w)
