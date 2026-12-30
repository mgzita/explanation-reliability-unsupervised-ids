"""
Prepare the Server Machine Dataset (SMD) for source-only training conditions.

Protocol
  1. Load every machine's benign training series and labeled test series.
  2. Deduplicate raw training rows globally (across all groups, first
     occurrence kept) BEFORE any split or scaling.
  3. Split each machine's remaining training rows chronologically:
     first (1 - VAL_FRACTION) train, last VAL_FRACTION validation.
  4. For each condition, fit the IQR scaler on that condition's source
     training rows only, then scale and clip to [-10, 10].
  5. Test rows: drop any row identical to a benign training or validation
     row, drop duplicate test rows, and drop anomalous rows identical to a
     benign test row. Scale with each condition's own scaler.
  6. Training size is matched across conditions (equal rows per source
     group, same total).
  7. Write an audit JSON with counts and clipping rates.

Usage:
    python prepare_smd.py --smd-root <ServerMachineDataset> --out <dir> [--target 2]
"""
import argparse, json, os
import numpy as np
import pandas as pd

VAL_FRACTION = 0.15
CLIP = 10.0
SEED = 42


def machines_by_group(train_dir):
    groups = {1: [], 2: [], 3: []}
    for f in sorted(os.listdir(train_dir)):
        if f.endswith(".txt"):
            groups[int(f[:-4].split("-")[1])].append(f)
    return groups


def row_keys(X):
    """Exact-match keys for float64 rows."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    return [r.tobytes() for r in X]


def fit_iqr(X):
    q1, q2, q3 = (np.percentile(X, p, axis=0) for p in (25, 50, 75))
    iqr = q3 - q1
    return q2, np.where(iqr == 0, 1.0, iqr), int((iqr == 0).sum())


def transform(X, med, iqr):
    Z = (X - med) / iqr
    clipped = float(np.mean(np.abs(Z) > CLIP) * 100)
    return np.clip(Z, -CLIP, CLIP).astype(np.float32), clipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smd-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=2, choices=[1, 2, 3])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr_dir = os.path.join(a.smd_root, "train")
    te_dir = os.path.join(a.smd_root, "test")
    lb_dir = os.path.join(a.smd_root, "test_label")
    groups = machines_by_group(tr_dir)
    audit = {"target_group": a.target, "val_fraction": VAL_FRACTION}

    # 1-3: load, global raw dedup, chronological split per machine
    seen, train_g, val_g = set(), {1: [], 2: [], 3: []}, {1: [], 2: [], 3: []}
    n_raw = n_kept = 0
    for g in (1, 2, 3):
        for f in groups[g]:
            X = pd.read_csv(os.path.join(tr_dir, f), header=None).values.astype(np.float64)
            n_raw += len(X)
            keep = np.zeros(len(X), bool)
            for i, k in enumerate(row_keys(X)):
                if k not in seen:
                    seen.add(k); keep[i] = True
            X = X[keep]; n_kept += len(X)
            cut = int(len(X) * (1 - VAL_FRACTION))
            train_g[g].append(X[:cut]); val_g[g].append(X[cut:])
    train_g = {g: np.vstack(v) for g, v in train_g.items()}
    val_g = {g: np.vstack(v) for g, v in val_g.items()}
    audit["train_rows_raw"], audit["train_rows_after_global_dedup"] = n_raw, n_kept
    audit["rows_per_group"] = {str(g): [len(train_g[g]), len(val_g[g])] for g in (1, 2, 3)}

    # conditions for the chosen target
    others = [g for g in (1, 2, 3) if g != a.target]
    conds = {"single_A": [others[0]], "diverse": others, "in_domain": [a.target]}
    audit["conditions"] = {k: v for k, v in conds.items()}

    # 6: matched sizes. Same total N; equal rows from each source group.
    n_tr = min(len(train_g[g]) * len(gs) for gs in conds.values() for g in gs)
    n_va = min(len(val_g[g]) * len(gs) for gs in conds.values() for g in gs)
    audit["matched_train_rows"], audit["matched_val_rows"] = n_tr, n_va
    rng = np.random.default_rng(SEED)

    def take(src, gs, n):
        per = n // len(gs)
        parts = [src[g][np.sort(rng.choice(len(src[g]), per, replace=False))] for g in gs]
        return np.vstack(parts)

    # 5: test target, filtered against all benign training/val rows
    benign_train = set(row_keys(np.vstack([train_g[g] for g in (1, 2, 3)] +
                                          [val_g[g] for g in (1, 2, 3)])))
    Xs, ys = [], []
    for f in groups[a.target]:
        Xs.append(pd.read_csv(os.path.join(te_dir, f), header=None).values.astype(np.float64))
        ys.append(pd.read_csv(os.path.join(lb_dir, f), header=None).values.astype(int).ravel())
    Xt, yt = np.vstack(Xs), np.concatenate(ys)
    n0 = len(Xt)
    keys = row_keys(Xt)
    drop_train = np.array([k in benign_train for k in keys])
    seen_t, drop_dup = set(), np.zeros(n0, bool)
    for i, k in enumerate(keys):
        if k in seen_t: drop_dup[i] = True
        else: seen_t.add(k)
    benign_test = {k for k, y in zip(keys, yt) if y == 0}
    drop_atk = np.array([(y == 1) and (k in benign_test) for k, y in zip(keys, yt)])
    # a benign row and an attack row with the same vector: keep the benign row
    keep = ~(drop_train | drop_dup | drop_atk)
    audit["test"] = {"rows_raw": n0, "dropped_identical_to_train_or_val": int(drop_train.sum()),
                     "dropped_duplicate": int(drop_dup.sum()),
                     "dropped_attack_identical_to_benign": int(drop_atk.sum()),
                     "rows_final": int(keep.sum()),
                     "benign_final": int(((yt == 0) & keep).sum()),
                     "attack_final": int(((yt == 1) & keep).sum())}
    Xt, yt = Xt[keep], yt[keep]

    # 4: per-condition scaler, scaled outputs
    audit["scalers"] = {}
    for name, gs in conds.items():
        Xtr = take(train_g, gs, n_tr); Xva = take(val_g, gs, n_va)
        med, iqr, n_zero = fit_iqr(Xtr)
        tr_s, c_tr = transform(Xtr, med, iqr)
        va_s, c_va = transform(Xva, med, iqr)
        te_s, c_te = transform(Xt, med, iqr)
        np.savez(os.path.join(a.out, f"smd_g{a.target}_{name}.npz"),
                 X_train=tr_s, X_val=va_s, X_test=te_s, y_test=yt,
                 median=med, iqr=iqr)
        audit["scalers"][name] = {"fit_rows": len(Xtr), "zero_iqr_features": n_zero,
                                  "pct_clipped_train": c_tr, "pct_clipped_val": c_va,
                                  "pct_clipped_test": c_te}
        print(f"{name}: train {tr_s.shape} val {va_s.shape} test {te_s.shape}, "
              f"clipped test {c_te:.2f}%")
    with open(os.path.join(a.out, f"smd_g{a.target}_audit.json"), "w") as fh:
        json.dump(audit, fh, indent=2)
    print(json.dumps(audit["test"], indent=2))


if __name__ == "__main__":
    main()
