"""
explain_attr.py -- Step 1. KernelSHAP and Integrated Gradients for every model, written one file per model.

Differences from the old step 1 (all deliberate):
  * strict loading via p2common (the checkpoint is exactly the trained model)
  * ONE fixed scorer per model, identical for both methods and all conditions
  * explained rows: fixed, stratified (half benign, half attack), SAME rows for every model, family and seed
    of a (dataset, condition)  -> across-seed differences cannot come from row sampling
  * background: 100 benign rows from the condition's SOURCE training data (never target rows)
  * IG baseline = mean of those background rows; steps fixed per FAMILY, never per condition
  * KernelSHAP seeded; a second seeded run on 100 rows gives a convergence check (rank correlation)
  * per-row attributions are saved (not only the means), so benign and attack rows can be analyzed separately
  * detector quality (raw AUROC on the full target set, non-finite score count) is stored with each model

Run (from the code folder, $env:KMP_DUPLICATE_LIB_OK="TRUE"):
    python explain_attr.py --dataset smd --cond single lodo3 indomain --families ae dae svdd flow
    python explain_attr.py --dataset unsw ...      python explain_attr.py --dataset iec104 --cond single lodo3 ...
Smoke test: add  --seeds 42 --neval 20 --nshap 300 --ig-steps 50
Output: <EXPL_ROOT>\\attr\\<dataset>_<cond>_<family>_seed<seed>.npz   (resumable)
"""
import argparse, os, time
import numpy as np, torch, shap
from captum.attr import IntegratedGradients
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
import p2common as c

OUT = os.path.join(c.EXPL, "attr")
IG_STEPS = {"ae": 300, "dae": 300, "svdd": 300, "flow": 2000}      # fixed per family, same in every condition


def run_ig(scorer, X, bg, steps):
    ig = IntegratedGradients(scorer)
    Xt = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    base = torch.tensor(bg.mean(axis=0, keepdims=True), dtype=torch.float32)
    attr, delta = ig.attribute(Xt, baselines=base, n_steps=steps, internal_batch_size=2000,
                               return_convergence_delta=True)
    with torch.no_grad():
        diff = (scorer(Xt).squeeze(-1) - scorer(base).squeeze(-1)).abs()
    rel = (delta.abs() / diff.clamp(min=1e-8)).numpy()
    return attr.detach().numpy(), float(np.median(rel))


def run_shap(scorer, X, bg, nsamples, seed):
    def f(x):
        with torch.no_grad():
            return scorer(torch.tensor(x, dtype=torch.float32)).squeeze(-1).numpy()
    np.random.seed(seed)
    ex = shap.KernelExplainer(f, bg)
    v = np.array(ex.shap_values(X, nsamples=nsamples, silent=True)).reshape(len(X), -1)
    fx = f(X)
    err = float(np.median(np.abs(ex.expected_value + v.sum(1) - fx) / np.maximum(np.abs(fx), 1e-8)))
    return v, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["unsw", "iec104", "smd"])
    ap.add_argument("--cond", nargs="+")
    ap.add_argument("--families", nargs="+", default=["ae", "dae", "svdd", "flow"])
    ap.add_argument("--seeds", nargs="+", type=int, default=c.SEEDS5)
    ap.add_argument("--neval", type=int, default=500)
    ap.add_argument("--nbg", type=int, default=100)
    ap.add_argument("--nshap", type=int, default=0, help="0 = 2*d + 2048")
    ap.add_argument("--ig-steps", type=int, default=0, help="0 = per-family default (flow 2000, others 300)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for cond in (a.cond or c.CONDS[a.dataset]):
        t = c.Task(a.dataset, cond)
        X, y = t.target(); bg = t.background(a.nbg, seed=0)
        ev = c.fixed_eval_rows(y, a.neval, seed=0); Xe = X[ev]
        nsh = a.nshap or (2 * t.d + 2048)
        print(f"[{a.dataset}/{cond}] target={len(X)} (benign {(y == 0).sum()}), explained={len(ev)}, d={t.d}, nshap={nsh}")
        for fam in a.families:
            for seed in a.seeds:
                out = os.path.join(OUT, f"{a.dataset}_{cond}_{fam}_seed{seed}.npz")
                if os.path.exists(out):
                    continue
                ck = t.find_ckpt(fam, seed)
                if ck is None:
                    print(f"[missing] {a.dataset}/{cond}/{fam}/seed{seed}"); continue
                t0 = time.time()
                sc, _ = c.make_scorer(fam, ck, t.d)
                s_all = c.scores(sc, X)
                auroc = roc_auc_score(y, np.nan_to_num(s_all, nan=1e30, posinf=1e30, neginf=-1e30))
                ss = np.nan_to_num(s_all, nan=1e30, posinf=1e30, neginf=-1e30)
                auprc = average_precision_score(y, ss)
                thr = np.percentile(ss[y == 0], 95); rec5 = float((ss[y == 1] > thr).mean())   # recall at 5% FPR, reporting only
                ig_v, ig_err = run_ig(sc, Xe, bg, a.ig_steps or IG_STEPS[fam])
                sh_v, sh_err = run_shap(sc, Xe, bg, nsh, 0)
                k = min(100, len(Xe)); sub = np.linspace(0, len(Xe) - 1, k).astype(int)
                sh_v2, _ = run_shap(sc, Xe[sub], bg, nsh, 1)
                conv = float(spearmanr(np.abs(sh_v[sub]).mean(0), np.abs(sh_v2).mean(0)).correlation)
                np.savez_compressed(out, feature_names=np.array(t.names), eval_idx=ev, y_eval=y[ev],
                                    shap_vals=sh_v.astype(np.float32), ig_vals=ig_v.astype(np.float32),
                                    shap_mean_abs=np.abs(sh_v).mean(0), ig_mean_abs=np.abs(ig_v).mean(0),
                                    shap_additivity_err=sh_err, ig_completeness_err=ig_err,
                                    shap_repeat_rho=conv, auroc_target=auroc, auprc_target=auprc, recall_at_5fpr=rec5,
                                    nonfinite_scores=int((~np.isfinite(s_all)).sum()),
                                    eval_scores=s_all[ev].astype(np.float32))
                print(f"[done] {a.dataset}/{cond}/{fam}/seed{seed} AUROC={auroc:.3f} "
                      f"SHAP add={sh_err:.4f} rep-rho={conv:.3f}  IG compl={ig_err:.4f}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
