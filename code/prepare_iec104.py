"""
Prepare the IEC 60870-5-104 dataset as an evaluation target for source-only
detectors.

Protocol
  1. Pool the train and test CSVs (target-only dataset, no training use).
  2. Map columns to the harmonized feature names, drop rows with NaN or
     infinite values.
  3. On RAW values: drop duplicate rows, and drop attack rows identical to a
     benign row.
  4. Apply log1p (negatives clipped to 0) to the log-transformed features.
  5. For each source condition, scale with THAT condition's source-only
     scaler (median and IQR fitted on its source training partitions) and
     clip to [-10, 10].
  6. Optional overlap audit against that condition's source training array.
  7. Write test arrays per condition plus an audit JSON.

Usage:
    python prepare_iec104.py --train-csv <train.csv> --test-csv <test.csv> \
        --out <dir> \
        --scaler single_A=<scaler_a.npz> --scaler diverse=<scaler_b.npz> \
        --log-cols flow_bytes_s,flow_duration,... \
        [--source-train single_A=<train_a.npz> ...]
The scaler files must hold the median ("median" or "q2") and "iqr", with
features in the order of FEATURE_NAMES below. Verify that order against the
feature list your source-only run selected.
"""
import argparse, json, os
import numpy as np
import pandas as pd

CLIP = 10.0
FEATURE_NAMES = [
    "bwd_avg_bytes_bulk", "bwd_iat_mean", "bwd_iat_std",
    "bwd_packet_length_mean", "bwd_packet_length_std", "bwd_packets_s",
    "destination_port", "flow_bytes_s", "flow_duration",
    "fwd_avg_bytes_bulk", "fwd_avg_packets_bulk", "fwd_iat_mean",
    "fwd_iat_min", "fwd_iat_std", "fwd_packet_length_mean",
    "init_win_bytes_backward", "init_win_bytes_forward", "subflow_fwd_bytes",
]
COLUMN_MAPPING = {
    "Bwd Byts/b Avg": "bwd_avg_bytes_bulk", "Bwd IAT Mean": "bwd_iat_mean",
    "Bwd IAT Std": "bwd_iat_std", "Bwd Pkt Len Mean": "bwd_packet_length_mean",
    "Bwd Pkt Len Std": "bwd_packet_length_std", "Bwd Pkts/s": "bwd_packets_s",
    "Dst Port": "destination_port", "Flow Byts/s": "flow_bytes_s",
    "Flow Duration": "flow_duration", "Fwd Byts/b Avg": "fwd_avg_bytes_bulk",
    "Fwd Pkts/b Avg": "fwd_avg_packets_bulk", "Fwd IAT Mean": "fwd_iat_mean",
    "Fwd IAT Min": "fwd_iat_min", "Fwd IAT Std": "fwd_iat_std",
    "Fwd Pkt Len Mean": "fwd_packet_length_mean",
    "Init Bwd Win Byts": "init_win_bytes_backward",
    "Init Fwd Win Byts": "init_win_bytes_forward",
    "Subflow Fwd Byts": "subflow_fwd_bytes",
}


def load_csv(path):
    df = pd.read_csv(path)
    missing = [c for c in COLUMN_MAPPING if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    X = df.rename(columns=COLUMN_MAPPING)[FEATURE_NAMES].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    y = (df["Label"].astype(str).str.strip().str.upper() != "NORMAL").astype(int)
    return X, y


def load_scaler(path):
    d = np.load(path, allow_pickle=True)
    med_key = next((k for k in d.keys() if "median" in k.lower()), None) or \
              next((k for k in d.keys() if k.lower() == "q2"), None)
    if med_key is None or "iqr" not in d.keys():
        raise ValueError(f"{path}: need median/q2 and iqr, found {list(d.keys())}")
    med, iqr = d[med_key].astype(np.float64), d["iqr"].astype(np.float64)
    if len(med) != len(FEATURE_NAMES) or len(iqr) != len(FEATURE_NAMES):
        raise ValueError(f"{path}: scaler has {len(med)} features, expected {len(FEATURE_NAMES)}")
    return med, np.where(iqr == 0, 1.0, iqr)


def parse_pairs(items):
    out = {}
    for s in items or []:
        k, v = s.split("=", 1)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scaler", action="append", required=True, help="name=path.npz")
    ap.add_argument("--source-train", action="append", help="name=path.npz with key X_train or X")
    ap.add_argument("--log-cols", required=True,
                    help="comma list of harmonized feature names that were log1p-transformed "
                         "in the source pipeline (copy from preprocessing/config.py)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log_cols = [c.strip() for c in a.log_cols.split(",") if c.strip()]
    bad = [c for c in log_cols if c not in FEATURE_NAMES]
    if bad:
        raise ValueError(f"--log-cols not in feature list: {bad}")
    scalers = {k: load_scaler(v) for k, v in parse_pairs(a.scaler).items()}
    src_train = parse_pairs(a.source_train)

    X1, y1 = load_csv(a.train_csv); X2, y2 = load_csv(a.test_csv)
    X = pd.concat([X1, X2], ignore_index=True); y = pd.concat([y1, y2], ignore_index=True)
    audit = {"rows_raw": int(len(X))}
    ok = ~X.isna().any(axis=1)
    audit["dropped_nan_or_inf"] = int((~ok).sum())
    X, y = X[ok].reset_index(drop=True), y[ok].reset_index(drop=True)

    # dedup on RAW values, before any transform
    dup = X.assign(__y=y.values).duplicated(keep="first").values
    audit["dropped_duplicate_rows"] = int(dup.sum())
    X, y = X[~dup].reset_index(drop=True), y[~dup].reset_index(drop=True)
    benign_keys = {r.tobytes() for r in np.ascontiguousarray(X[y == 0].values, dtype=np.float64)}
    atk_same = np.array([(yy == 1) and (r.tobytes() in benign_keys)
                         for r, yy in zip(np.ascontiguousarray(X.values, dtype=np.float64), y.values)])
    audit["dropped_attack_identical_to_benign"] = int(atk_same.sum())
    X, y = X[~atk_same].reset_index(drop=True), y[~atk_same].reset_index(drop=True)
    audit["rows_final"] = int(len(X))
    audit["benign_final"], audit["attack_final"] = int((y == 0).sum()), int((y == 1).sum())

    Xl = X.copy()
    for c in log_cols:
        audit.setdefault("negatives_clipped", {})[c] = int((Xl[c] < 0).sum())
        Xl[c] = np.log1p(Xl[c].clip(lower=0))
    Xl = Xl.values.astype(np.float64)
    yv = y.values.astype(np.int64)

    audit["conditions"] = {}
    for name, (med, iqr) in scalers.items():
        Z = (Xl - med) / iqr
        pct = (np.abs(Z) > CLIP).mean(axis=0) * 100
        Zc = np.clip(Z, -CLIP, CLIP).astype(np.float32)
        info = {"pct_clipped_by_feature": dict(zip(FEATURE_NAMES, [round(float(p), 2) for p in pct])),
                "pct_clipped_overall": round(float((np.abs(Z) > CLIP).mean() * 100), 2)}
        if name in src_train:
            d = np.load(src_train[name])
            S = d["X_train"] if "X_train" in d.files else d["X"]
            skeys = {r.tobytes() for r in np.ascontiguousarray(S, dtype=np.float32)}
            ov = sum(r.tobytes() in skeys for r in np.ascontiguousarray(Zc, dtype=np.float32))
            info["rows_identical_to_source_train"] = int(ov)
        np.savez(os.path.join(a.out, f"iec104_{name}.npz"), X=Zc, y=yv)
        audit["conditions"][name] = info
        print(f"{name}: X {Zc.shape}, {info['pct_clipped_overall']}% of values clipped")
    with open(os.path.join(a.out, "iec104_audit.json"), "w") as fh:
        json.dump(audit, fh, indent=2)
    print(json.dumps({k: v for k, v in audit.items() if k != "conditions"}, indent=2))


if __name__ == "__main__":
    main()
