"""
verify_loading.py -- proves the checkpoints load and score correctly BEFORE any explanation is computed.
For every available (condition, family, seed) it recomputes the UNSW AUROC from the checkpoint and compares
it with the AUROC that was recorded in the training CSV. Any difference above 1e-4 means the loading is wrong.

    $env:KMP_DUPLICATE_LIB_OK="TRUE"
    python verify_loading.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import p2common as c

# training CSV and the row to compare, per condition
CSV = {"single": ("{fam}_single.csv", None), "lodo3": ("{fam}_lodo-unsw.csv", "lodo-unsw"),
       "indomain": ("{fam}_singleunsw.csv", None)}
bad = 0; n = 0
for cond, spec in c.UNSW_CONDS.items():
    X, y = c.load_target(cond)
    for fam in ["ae", "dae", "svdd"]:
        for seed in c.SEEDS5:
            ck = c.ckpt_path(cond, fam, seed)
            if not os.path.exists(ck):
                continue
            csvname, fold = CSV[cond]
            csvp = os.path.join(c.ROOT, spec["folder"], "results", csvname.format(fam=fam))
            if not os.path.exists(csvp) and cond == "lodo3":
                csvp = csvp.replace("_lodo-unsw.csv", "_lodo.csv")
            if not os.path.exists(csvp):
                print("[no csv]", csvp); continue
            d = pd.read_csv(csvp)
            d = d[d.seed == seed]
            if fold is not None and "fold" in d.columns:
                d = d[d.fold == fold]
            if d.empty:
                print("[no row]", cond, fam, seed); continue
            ref = float(d["unsw_AUC"].iloc[0])
            sc, meta = c.make_scorer(fam, ck, X.shape[1])
            auc = roc_auc_score(y, c.scores(sc, X))
            ok = abs(auc - ref) < 1e-4
            n += 1; bad += (not ok)
            print(f"{'OK ' if ok else 'BAD'} {cond:8s} {fam:5s} seed{seed:<4d} recomputed={auc:.5f} recorded={ref:.5f}")
print(f"\n{n} checked, {bad} mismatches")
sys.exit(1 if bad else 0)
