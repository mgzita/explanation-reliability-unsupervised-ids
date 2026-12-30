"""
explain_inject2.py -- injection test with a CLEAN-ROW CONTROL and a CHANGE-BASED rank.

Why: in explain_inject.py the rank of the injected feature is read from |attribution| of the injected row. A feature
that already carries a large attribution on the clean row (for example because target rows sit far from the
background) is counted as a hit even when the injection does nothing (diag_inject.py: features with 0 responsive
rows still reach top-3 in 50-66% of rows). Here the SAME rows are also explained before injection, and two extra
measures are stored per row:
  rank_clean / top3_clean : rank of feature j in |attribution| of the CLEAN row (placebo, delta = 0)
  rank_chg / top3_chg     : rank of feature j in |attribution(injected) - attribution(clean)|  (the change caused
                            by the injection, which is what the injection should explain)
Everything else is identical to explain_inject.py. Output: <EXPL_ROOT>\\results\\inject2\\ (the old results are kept).

(original description follows)
explain_inject.py -- Step 2. Injection test (RQ4, correctness by construction).

For every non-excluded feature j, benign TARGET rows get +delta * (benign SD of feature j) added to feature j only
(then clipped to +-10 like all model inputs). The correct explanation of the score change is feature j. We record the
rank of feature j in |SHAP| and |IG|. Deltas 1, 2, 3, 4 are all run on the SAME rows.

Excluded features (reported in the output, never silently dropped):
  * saturated  : clipped at +-10 in more than 50% of target rows  (scaler saturation)
  * constant   : zero SD among benign target rows
Both are listed per task so the manuscript can name them.

Per row we store the rank, top-1/3/5 hits, the attribution share of feature j, the score change, and whether the model
responded (|score change| > SD of clean scores). The headline is the hit rate over ALL rows, against chance 3/d.
The responsive subset is secondary. Background = 100 benign SOURCE rows (same as explain_attr.py).

    python explain_inject.py --dataset smd --cond single lodo3 indomain
Smoke test: add  --seeds 42 --per 2 --nshap 300 --ig-steps 50 --deltas 2
Output: <EXPL_ROOT>\\results\\inject\\<dataset>_<cond>_<family>_seed<seed>.csv  (resumable)
"""
import argparse, json, os, time
import numpy as np, pandas as pd
import p2common as c
from explain_attr import run_ig, run_shap, IG_STEPS

OUT = os.path.join(c.EXPL, "results", "inject2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["unsw", "iec104", "smd"])
    ap.add_argument("--cond", nargs="+")
    ap.add_argument("--families", nargs="+", default=["ae", "dae", "svdd", "flow"])
    ap.add_argument("--seeds", nargs="+", type=int, default=c.SEEDS5)
    ap.add_argument("--deltas", nargs="+", type=float, default=[1.0, 2.0, 3.0, 4.0])
    ap.add_argument("--per", type=int, default=5, help="rows injected per feature")
    ap.add_argument("--nbg", type=int, default=100)
    ap.add_argument("--nshap", type=int, default=0)
    ap.add_argument("--ig-steps", type=int, default=0)
    ap.add_argument("--sat-thresh", type=float, default=0.5)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for cond in (a.cond or c.CONDS[a.dataset]):
        t = c.Task(a.dataset, cond)
        X, y = t.target(); Xb = X[y == 0]; bg = t.background(a.nbg, seed=0)
        sat = c.saturation(X); sd = Xb.std(axis=0)
        excl = np.where((sat > a.sat_thresh) | (sd < 1e-6))[0]
        use = np.array([j for j in range(t.d) if j not in set(excl)])
        info = dict(dataset=a.dataset, cond=cond, excluded=[dict(feature=t.names[j], pct_clipped=float(sat[j]),
                    reason="saturated" if sat[j] > a.sat_thresh else "constant") for j in excl])
        with open(os.path.join(OUT, f"excluded_{a.dataset}_{cond}.json"), "w") as f:
            json.dump(info, f, indent=1)
        need = len(use) * a.per
        if len(Xb) < need:
            print(f"[{a.dataset}/{cond}] only {len(Xb)} benign rows, need {need}; lower --per"); continue
        rng = np.random.default_rng(0)
        idx = rng.choice(len(Xb), need, replace=False)
        feat = np.repeat(use, a.per); Xclean = Xb[idx]
        sdv = np.where(sd < 1e-6, 1.0, sd)
        nsh = a.nshap or (2 * t.d + 2048)
        print(f"[{a.dataset}/{cond}] {len(feat)} injected rows, {len(use)} features used, excluded: "
              f"{[t.names[j] for j in excl]}, chance top-3 = {3 / len(use):.2f}")
        for fam in a.families:
            for seed in a.seeds:
                out = os.path.join(OUT, f"{a.dataset}_{cond}_{fam}_seed{seed}.csv")
                if os.path.exists(out):
                    continue
                ck = t.find_ckpt(fam, seed)
                if ck is None:
                    print(f"[missing] {a.dataset}/{cond}/{fam}/seed{seed}"); continue
                t0 = time.time(); sc, _ = c.make_scorer(fam, ck, t.d)
                s_clean = c.scores(sc, Xclean); sd_clean = float(np.nanstd(s_clean))
                rows = []
                ig_c, _ = run_ig(sc, Xclean, bg, a.ig_steps or IG_STEPS[fam])
                sh_c, _ = run_shap(sc, Xclean, bg, nsh, 0)
                clean = {"shap": sh_c, "ig": ig_c}
                ar = np.arange(len(feat))
                for dl in a.deltas:
                    Xinj = Xclean.copy()
                    Xinj[np.arange(len(feat)), feat] += dl * sdv[feat]
                    Xinj = np.clip(Xinj, -10, 10)
                    dscore = c.scores(sc, Xinj) - s_clean
                    resp = np.abs(dscore) > sd_clean
                    ig_v, ig_err = run_ig(sc, Xinj, bg, a.ig_steps or IG_STEPS[fam])
                    sh_v, sh_err = run_shap(sc, Xinj, bg, nsh, 0)
                    for m, v, err in (("shap", sh_v, sh_err), ("ig", ig_v, ig_err)):
                        A = np.abs(v); aj = A[ar, feat]
                        rank = 1 + (A > aj[:, None]).sum(axis=1)
                        Ac = np.abs(clean[m]); acj = Ac[ar, feat]
                        rank_c = 1 + (Ac > acj[:, None]).sum(axis=1)
                        Ach = np.abs(v - clean[m]); achj = Ach[ar, feat]
                        rank_h = 1 + (Ach > achj[:, None]).sum(axis=1)
                        share = aj / np.maximum(A.sum(axis=1), 1e-12)
                        rows += [dict(dataset=a.dataset, cond=cond, family=fam, seed=seed, method=m, delta=dl,
                                      row=i, feat=int(feat[i]), feat_name=t.names[feat[i]], d=len(use),
                                      rank=int(rank[i]), top1=int(rank[i] <= 1), top3=int(rank[i] <= 3),
                                      rank_clean=int(rank_c[i]), top3_clean=int(rank_c[i] <= 3),
                                      rank_chg=int(rank_h[i]), top3_chg=int(rank_h[i] <= 3),
                                      top5=int(rank[i] <= 5), share=float(share[i]), dscore=float(dscore[i]),
                                      responsive=int(resp[i]), method_err=err) for i in range(len(feat))]
                pd.DataFrame(rows).to_csv(out, index=False)
                r = pd.DataFrame(rows); r = r[r.delta == r.delta.max()]
                print(f"[done] {a.dataset}/{cond}/{fam}/seed{seed} " + "  ".join(
                    f"{m}: top3={g.top3.mean():.2f} clean={g.top3_clean.mean():.2f} chg={g.top3_chg.mean():.2f}" for m, g in r.groupby("method")) + f"  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
