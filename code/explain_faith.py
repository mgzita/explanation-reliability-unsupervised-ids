"""
explain_faith.py -- Step 3. Faithfulness (RQ3) and agreement with independent reference rankings (RQ4), per model.

Faithfulness: permute the top-k features (ranked by SHAP, or by IG) of the TRAINED model on held-out target rows
(the explained rows are removed, so ranking and testing never share rows), and compare with k random features and the
k least-important features. Features in the block are permuted together with one shared row permutation.
  shift = 1 - Spearman(full scores, permuted scores)   label-free, unaffected by score inversion   (primary)
  d_auroc = AUROC(full) - AUROC(permuted)              raw AUROC, signed                           (secondary)
k = 1, 3, 5, 10.

Reference rankings for RQ4 (both independent of SHAP and IG):
  perm   : permutation importance per feature on the trained model (shift measure)
  label  : univariate separation of attack from benign, |AUROC(feature, label) - 0.5|, computed on the target set
Agreement = Spearman and top-3 / top-5 Jaccard between each method's mean |attribution| and each reference.

    python explain_faith.py --dataset smd --cond single lodo3 indomain
Smoke test: add  --seeds 42 --maxrows 2000 --nrandom 3 --ks 1 3
Output: <EXPL_ROOT>\\results\\faith\\rq3_<...>.csv and agree_<...>.csv per model (resumable)
"""
import argparse, os, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import p2common as c

OUT = os.path.join(c.EXPL, "results", "faith")
ATTR = os.path.join(c.EXPL, "attr")


def auc(y, s):
    return roc_auc_score(y, np.nan_to_num(s, nan=1e30, posinf=1e30, neginf=-1e30))


def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).correlation) if ok.sum() > 2 else np.nan


def jac(a, b):
    a, b = set(a), set(b); return len(a & b) / len(a | b)


def top(v, k, largest=True):
    return np.argsort(-v if largest else v, kind="stable")[:k]


def effect(sc, X, y, s_full, auc_full, cols, rng):
    Xp = X.copy(); perm = rng.permutation(len(X)); Xp[:, cols] = X[perm][:, cols]
    s = c.scores(sc, Xp)
    return auc_full - auc(y, s), 1 - rho(s_full, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["unsw", "iec104", "smd"])
    ap.add_argument("--cond", nargs="+")
    ap.add_argument("--families", nargs="+", default=["ae", "dae", "svdd", "flow"])
    ap.add_argument("--seeds", nargs="+", type=int, default=c.SEEDS5)
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10])
    ap.add_argument("--nrandom", type=int, default=20)
    ap.add_argument("--maxrows", type=int, default=50000)
    ap.add_argument("--perm-rows", type=int, default=20000)
    ap.add_argument("--perm-reps", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for cond in (a.cond or c.CONDS[a.dataset]):
        t = c.Task(a.dataset, cond); X0, y0 = t.target(); d = t.d
        # label-based reference ranking (model independent)
        sub = np.random.default_rng(0).choice(len(X0), min(len(X0), 100000), replace=False)
        ref_label = np.array([abs(auc(y0[sub], X0[sub, j]) - 0.5) for j in range(d)])
        for fam in a.families:
            for seed in a.seeds:
                tag = f"{a.dataset}_{cond}_{fam}_seed{seed}"
                if os.path.exists(os.path.join(OUT, f"agree_{tag}.csv")):
                    continue
                ap_ = os.path.join(ATTR, tag + ".npz")
                ck = t.find_ckpt(fam, seed)
                if not os.path.exists(ap_) or ck is None:
                    print(f"[missing] {tag}"); continue
                t0 = time.time(); z = np.load(ap_, allow_pickle=True)
                keep = np.ones(len(X0), bool); keep[z["eval_idx"]] = False
                X, y = X0[keep], y0[keep]
                if len(X) > a.maxrows:
                    s_ = np.random.default_rng(0).choice(len(X), a.maxrows, replace=False); X, y = X[s_], y[s_]
                sc, _ = c.make_scorer(fam, ck, d)
                s_full = c.scores(sc, X); auc_full = auc(y, s_full)
                rng = np.random.default_rng(seed); rows = []
                for k in [k for k in a.ks if k < d]:
                    rnd = [effect(sc, X, y, s_full, auc_full, rng.choice(d, k, replace=False), rng)
                           for _ in range(a.nrandom)]
                    r_auc, r_sh = np.nanmean([r[0] for r in rnd]), np.nanmean([r[1] for r in rnd])
                    for m in ("shap", "ig"):
                        v = z[f"{m}_mean_abs"]
                        tp = effect(sc, X, y, s_full, auc_full, top(v, k), rng)
                        lo = effect(sc, X, y, s_full, auc_full, top(v, k, False), rng)
                        rows.append(dict(dataset=a.dataset, cond=cond, family=fam, seed=seed, method=m, k=k,
                                         auroc_full=auc_full, n_test=len(X), d_auroc_top=tp[0], d_auroc_random=r_auc,
                                         d_auroc_least=lo[0], shift_top=tp[1], shift_random=r_sh, shift_least=lo[1]))
                # permutation importance (model based reference)
                Xp = X[:a.perm_rows].copy(); yp = y[:a.perm_rows]; sp = c.scores(sc, Xp)
                shift_imp = np.zeros(d)
                for j in range(d):
                    col = Xp[:, j].copy(); vals = []
                    for _ in range(a.perm_reps):
                        Xp[:, j] = col[rng.permutation(len(Xp))]; vals.append(1 - rho(sp, c.scores(sc, Xp)))
                    Xp[:, j] = col; shift_imp[j] = np.nanmean(vals)
                ag = []
                for m in ("shap", "ig"):
                    v = z[f"{m}_mean_abs"]
                    for ref_name, ref in (("perm", shift_imp), ("label", ref_label)):
                        ag.append(dict(dataset=a.dataset, cond=cond, family=fam, seed=seed, method=m, reference=ref_name,
                                       spearman=rho(v, ref), jaccard_top3=jac(top(v, 3), top(ref, 3)),
                                       jaccard_top5=jac(top(v, 5), top(ref, 5)), auroc_full=auc_full))
                pd.DataFrame(rows).to_csv(os.path.join(OUT, f"rq3_{tag}.csv"), index=False)
                pd.DataFrame(ag).to_csv(os.path.join(OUT, f"agree_{tag}.csv"), index=False)
                print(f"[done] {tag} AUROC={auc_full:.3f} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
