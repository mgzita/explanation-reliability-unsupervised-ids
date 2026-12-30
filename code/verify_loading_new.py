"""
verify_loading_new.py -- same check as verify_loading.py for the models trained in this project
(UNSW flow, UNSW in-domain AE and Deep SVDD, and every SMD model).

Each folder <EXPL_ROOT>\\models\\<dataset>_<condition>\\ has a training_log.csv with rows
    family,seed,train_rows,target_AUROC,non_finite_scores
The AUROC is recomputed from the checkpoint with the strict loader and compared with the logged value.
A difference above 1e-4 means the loading is wrong.  IEC-104 uses the UNSW models, so it is covered here.

    $env:KMP_DUPLICATE_LIB_OK="TRUE"
    python verify_loading_new.py
"""
import os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
import p2common as c

bad = n = missing = 0
for ds in ("unsw", "smd"):
    for cond in c.CONDS[ds]:
        t = c.Task(ds, cond)
        logp = os.path.join(c.MODELS_DIR, f"{ds}_{cond}", "training_log.csv")
        if not os.path.exists(logp):
            print(f"[no log] {logp}"); continue
        logged = {}
        for line in open(logp):
            p = line.strip().split(",")
            if len(p) >= 4:
                logged[(p[0], int(p[1]))] = float(p[3])          # a later row replaces an earlier one
        X, y = t.target()
        for (fam, seed), ref in sorted(logged.items()):
            ck = t.ckpt_new(fam, seed)
            if not os.path.exists(ck):
                print(f"[missing ckpt] {ck}"); missing += 1; continue
            sc, _ = c.make_scorer(fam, ck, t.d)
            s = c.scores(sc, X)
            auc = roc_auc_score(y, np.nan_to_num(s))
            ok = abs(auc - ref) < 1e-4
            n += 1; bad += (not ok)
            print(f"{'OK ' if ok else 'BAD'} {ds:5s} {cond:8s} {fam:5s} seed{seed:<4d} recomputed={auc:.5f} logged={ref:.5f}")
print(f"\n{n} checked, {bad} mismatches, {missing} missing checkpoints")
sys.exit(1 if (bad or missing) else 0)
