"""
retrain_faith.py -- retraining-based faithfulness (comprehensiveness and sufficiency) for every detector.

For each trained model (dataset, condition, family, seed) the explanation rankings from explain_attr.py
(global mean |attribution| of SHAP and IG) pick the top-k features. A NEW detector of the same family is then
trained, with the Paper 1 training code and the same seed, on the source benign training data:
    comprehensiveness (compr): top-k features REMOVED  (d - k features remain)
    sufficiency       (suff) : ONLY the top-k features kept (k features)
and evaluated on the same target rows with raw AUROC. A random k-subset (one per seed and k, shared by both
methods) is the baseline. Raw AUROCs are stored; the analysis compares SHAP top-k and IG top-k against random.

Identical feature sets are trained once (SHAP and IG often pick the same top-k), and the job is resumable:
every finished retrain is appended to  <EXPL_ROOT>\\retrain\\retrain_faith.csv  and skipped on the next run.

Run (from the code folder, $env:KMP_DUPLICATE_LIB_OK="TRUE"); needs explain_attr.py output for the model:
    python retrain_faith.py --dataset unsw --cond single lodo3 indomain --families ae dae svdd --ks 3 5 10
    python retrain_faith.py --dataset unsw --cond single lodo3 indomain --families flow --ks 5
    python retrain_faith.py --dataset smd  --cond single lodo3 indomain --families ae dae svdd flow --ks 5
Smoke test: add  --seeds 42 --ks 5 --max-rows 5000 --max-epochs 2
"""
import argparse, csv, os, time
import numpy as np, torch
from sklearn.metrics import roc_auc_score
import p2common as c
from train_models import train, EPOCHS

OUT_DIR = os.path.join(c.EXPL, "retrain")
OUT_CSV = os.path.join(OUT_DIR, "retrain_faith.csv")
FIELDS = ["dataset", "cond", "family", "seed", "mode", "k", "ranking", "features", "n_features",
          "auroc_reduced", "auroc_full", "nonfinite", "seconds"]


def build_scorer(family, model, center):
    if family in ("ae", "dae"):
        sc = c.ReconScorer(model)
    elif family == "svdd":
        sc = c.SVDDScorer(model, center)
    else:
        sc = c.FlowScorer(model)
    for p in sc.parameters():
        p.requires_grad_(False)
    return sc.eval()


def load_done():
    done, cache = set(), {}
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["dataset"], r["cond"], r["family"], r["seed"], r["mode"], r["k"], r["ranking"]))
                cache[(r["dataset"], r["cond"], r["family"], r["seed"], r["mode"], r["features"])] = float(r["auroc_reduced"])
    return done, cache


def append(row):
    os.makedirs(OUT_DIR, exist_ok=True)
    new = not os.path.exists(OUT_CSV)
    with open(OUT_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["unsw", "iec104", "smd"])
    ap.add_argument("--cond", nargs="+")
    ap.add_argument("--families", nargs="+", default=["ae", "dae", "svdd", "flow"])
    ap.add_argument("--seeds", nargs="+", type=int, default=c.SEEDS5)
    ap.add_argument("--ks", nargs="+", type=int, default=[3, 5, 10])
    ap.add_argument("--rankings", nargs="+", default=["shap", "ig", "random"], choices=["shap", "ig", "random", "random2", "random3", "random4", "random5"])
    ap.add_argument("--modes", nargs="+", default=["compr", "suff"], choices=["compr", "suff"])
    ap.add_argument("--max-rows", type=int, default=0, help="smoke test only")
    ap.add_argument("--max-epochs", type=int, default=EPOCHS)
    a = ap.parse_args()
    done, cache = load_done()
    for cond in (a.cond or c.CONDS[a.dataset]):
        t = c.Task(a.dataset, cond)
        Xtr, Xva = t.train_val(); X, y = t.target()
        if a.max_rows:
            Xtr, Xva = Xtr[:a.max_rows], Xva[:a.max_rows // 5]
        for fam in a.families:
            for seed in a.seeds:
                af = os.path.join(c.EXPL, "attr", f"{a.dataset}_{cond}_{fam}_seed{seed}.npz")
                if not os.path.exists(af):
                    print(f"[missing attributions] {a.dataset}/{cond}/{fam}/seed{seed}"); continue
                z = np.load(af, allow_pickle=True)
                rank = {"shap": np.argsort(-z["shap_mean_abs"], kind="stable"),
                        "ig": np.argsort(-z["ig_mean_abs"], kind="stable")}
                auc_full = float(z["auroc_target"])
                for k in a.ks:
                    if k >= t.d:
                        continue
                    rank["random"] = np.random.default_rng(1000 * seed + k).permutation(t.d)
                    for j in (2, 3, 4, 5):
                        rank[f"random{j}"] = np.random.default_rng(1000 * seed + k + 100000 * j).permutation(t.d)
                    for mode in a.modes:
                        for rk in a.rankings:
                            key = (a.dataset, cond, fam, str(seed), mode, str(k), rk)
                            if key in done:
                                continue
                            top = np.sort(rank[rk][:k])
                            keep = np.setdiff1d(np.arange(t.d), top) if mode == "compr" else top
                            fstr = ";".join(str(int(i)) for i in keep)
                            ck = (a.dataset, cond, fam, str(seed), mode, fstr)
                            t0 = time.time()
                            if ck in cache:
                                auc, nf, sec = cache[ck], 0, 0.0
                            else:
                                model, center = train(fam, Xtr[:, keep], Xva[:, keep], seed, a.max_epochs)
                                sc = build_scorer(fam, model, center)
                                s = c.scores(sc, X[:, keep])
                                nf = int((~np.isfinite(s)).sum())
                                auc = float(roc_auc_score(y, np.nan_to_num(s, nan=1e30, posinf=1e30, neginf=-1e30)))
                                cache[ck] = auc; sec = time.time() - t0
                            append(dict(dataset=a.dataset, cond=cond, family=fam, seed=seed, mode=mode, k=k, ranking=rk,
                                        features=fstr, n_features=len(keep), auroc_reduced=f"{auc:.5f}",
                                        auroc_full=f"{auc_full:.5f}", nonfinite=nf, seconds=f"{sec:.0f}"))
                            done.add(key)
                            print(f"[done] {a.dataset}/{cond}/{fam}/seed{seed} {mode} k={k} {rk}: "
                                  f"AUROC {auc:.3f} (full {auc_full:.3f}) {sec:.0f}s")


if __name__ == "__main__":
    main()
