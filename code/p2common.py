"""
p2common.py  -- shared loading for the explanation experiments (Paper 2).

Loads the checkpoints exactly as they were written by the training code (dict with keys
"state", "center", "p1", "p99", "tau"), with STRICT state-dict loading, using the same model classes
as training. Every model gets ONE fixed scorer, the same in every condition and for every method.

Conditions for the UNSW target (folder inside artefacts_v3_foldscale, checkpoint tag):
    single   -> src_cic17        tag "single"
    lodo3    -> src_cic17_cic18  tag "lodo-unsw"     (Diverse)
    indomain -> src_unsw         tag "singleunsw"
"""
import os
import numpy as np
import torch
import torch.nn as nn

ROOT = os.environ.get("V3_FOLD", r"C:\MLProject\zero_day_project\artefacts_v3_foldscale")
SEEDS5 = [42, 123, 456, 789, 999]
SEEDS10 = SEEDS5 + [111, 222, 333, 444, 555]

UNSW_CONDS = {
    "single":   dict(folder="src_cic17",       tag="single",     source_envs=["cic17"]),
    "lodo3":    dict(folder="src_cic17_cic18", tag="lodo-unsw",  source_envs=["cic17", "cic18"]),
    "indomain": dict(folder="src_unsw",        tag="singleunsw", source_envs=["unsw"]),
}


class AE(nn.Module):                      # identical to training (no ReLU on the 8-d bottleneck)
    def __init__(self, d=18):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
                                 nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 8))
        self.dec = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 32), nn.ReLU(),
                                 nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, d))

    def forward(self, x):
        return self.dec(self.enc(x))


class SVDDNet(nn.Module):
    def __init__(self, d=18, z=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64, bias=False), nn.ReLU(), nn.Linear(64, 32, bias=False),
                                 nn.ReLU(), nn.Linear(32, z, bias=False))

    def forward(self, x):
        return self.net(x)


class ReconScorer(nn.Module):             # AE and DAE: mean squared reconstruction error
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return ((self.m(x) - x) ** 2).mean(dim=1, keepdim=True)


class SVDDScorer(nn.Module):              # squared distance to the stored centre
    def __init__(self, m, c):
        super().__init__(); self.m = m; self.register_buffer("c", c.clone().float())

    def forward(self, x):
        return ((self.m(x) - self.c) ** 2).sum(dim=1, keepdim=True)


class _Coupling(nn.Module):
    def __init__(self, dim, hidden, mask):
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, dim * 2))

    def forward(self, x):
        xm = x * self.mask
        s, t = self.net(xm).chunk(2, dim=1)
        s = torch.tanh(s) * (1 - self.mask); t = t * (1 - self.mask)
        return xm + (1 - self.mask) * (x * torch.exp(s) + t), s.sum(dim=1)


class Flow(nn.Module):
    def __init__(self, dim, n_layers=6, hidden=64):
        super().__init__()
        masks = []
        for i in range(n_layers):
            m = torch.zeros(dim); m[i % 2::2] = 1; masks.append(m)
        self.layers = nn.ModuleList([_Coupling(dim, hidden, m) for m in masks])

    def log_prob(self, x):
        ld = torch.zeros(x.shape[0], device=x.device); z = x
        for l in self.layers:
            z, d = l(z); ld = ld + d
        return -0.5 * (z ** 2 + np.log(2 * np.pi)).sum(dim=1) + ld


class FlowScorer(nn.Module):              # raw negative log-likelihood, no clamping, no log transform
    def __init__(self, f):
        super().__init__(); self.f = f

    def forward(self, x):
        return (-self.f.log_prob(x)).unsqueeze(1)


def make_scorer(family, ckpt, d):
    """Strict load. Returns (scorer, meta). Raises if any key is missing or unexpected."""
    obj = torch.load(ckpt, map_location="cpu")
    if not (isinstance(obj, dict) and "state" in obj):
        raise ValueError(f"{ckpt}: expected a dict with 'state' (got {type(obj)}); keys={list(obj)[:5] if isinstance(obj, dict) else ''}")
    meta = {k: obj[k] for k in ("p1", "p99", "tau") if k in obj}
    if family in ("ae", "dae"):
        m = AE(d); m.load_state_dict(obj["state"], strict=True); sc = ReconScorer(m)
    elif family == "svdd":
        m = SVDDNet(d); m.load_state_dict(obj["state"], strict=True)
        c = obj.get("center")
        if c is None or not torch.is_tensor(c) or float(c.abs().sum()) == 0.0:
            raise ValueError(f"{ckpt}: SVDD centre missing or all zeros")
        sc = SVDDScorer(m, c)
    elif family == "flow":
        f = Flow(d); f.load_state_dict(obj["state"], strict=True); sc = FlowScorer(f)
    else:
        raise ValueError(family)
    for p in sc.parameters():
        p.requires_grad_(False)
    return sc.eval(), meta


def ckpt_path(cond, family, seed, root=ROOT, spec=UNSW_CONDS):
    s = spec[cond]
    return os.path.join(root, s["folder"], "results", f"model_{family}_{s['tag']}_seed{seed}.pt")


def _clip(a):
    return np.clip(a, -10, 10).astype(np.float32)


def load_target(cond, root=ROOT, spec=UNSW_CONDS, name="test_unsw_702010.npz"):
    d = np.load(os.path.join(root, spec[cond]["folder"], "data", name))
    return _clip(d["X"]), d["y"].astype(int)


def load_background(cond, n=100, seed=0, root=ROOT, spec=UNSW_CONDS):
    """Benign rows from the condition's own SOURCE training partitions (never target rows)."""
    rng = np.random.default_rng(seed)
    parts = []
    for e in spec[cond]["source_envs"]:
        parts.append(_clip(np.load(os.path.join(root, spec[cond]["folder"], "data", f"train_benign_{e}.npz"))["X"]))
    X = np.concatenate(parts)
    return X[rng.choice(len(X), size=min(n, len(X)), replace=False)]


def fixed_eval_rows(y, n=500, seed=0):
    """Fixed, stratified explained rows (n/2 benign, n/2 attack), identical for every model and seed."""
    rng = np.random.default_rng(seed)
    b, a = np.where(y == 0)[0], np.where(y == 1)[0]
    h = n // 2
    return np.sort(np.concatenate([rng.choice(b, min(h, len(b)), replace=False),
                                   rng.choice(a, min(h, len(a)), replace=False)]))


def scores(scorer, X, bs=20000):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(scorer(torch.tensor(X[i:i + bs], dtype=torch.float32)).squeeze(-1).numpy())
    s = np.concatenate(out)
    return s


# ------------------------------------------------------------------------------------------------
# Tasks: (dataset, condition) -> checkpoints, target rows, source-benign background, feature names.
#   unsw   : Paper 1 splits (artefacts_v3_foldscale)        conditions single, lodo3, indomain
#   iec104 : same source models as UNSW single / lodo3, target = prepared IEC-104 rows
#   smd    : models trained here, data from prepare_smd.py   conditions single, lodo3, indomain
# ------------------------------------------------------------------------------------------------
EXPL = os.environ.get("EXPL_ROOT", r"C:\MLProject\explainability")
DATA_DIR = os.path.join(EXPL, "data")
MODELS_DIR = os.path.join(EXPL, "models")

FEATS18 = ["bwd_avg_bytes_bulk", "bwd_iat_mean", "bwd_iat_std", "bwd_packet_length_mean", "bwd_packet_length_std",
           "bwd_packets_s", "destination_port", "flow_bytes_s", "flow_duration", "fwd_avg_bytes_bulk",
           "fwd_avg_packets_bulk", "fwd_iat_mean", "fwd_iat_min", "fwd_iat_std", "fwd_packet_length_mean",
           "init_win_bytes_backward", "init_win_bytes_forward", "subflow_fwd_bytes"]
FEATS19 = ["bwd_avg_bytes_bulk", "bwd_iat_mean", "bwd_iat_min", "bwd_iat_std", "bwd_packet_length_mean",
           "bwd_packet_length_std", "bwd_packets_s", "destination_port", "flow_bytes_s", "fwd_avg_bytes_bulk",
           "fwd_avg_packets_bulk", "fwd_iat_min", "fwd_packet_length_mean", "init_win_bytes_backward",
           "subflow_bwd_bytes", "subflow_bwd_packets", "subflow_fwd_bytes", "subflow_fwd_packets",
           "total_length_of_fwd_packets"]
FEATS_SMD = [f"smd_feat_{i:02d}" for i in range(38)]
SMD_NAME = {"single": "single_A", "lodo3": "diverse", "indomain": "in_domain"}
IEC_NAME = {"single": "single_A", "lodo3": "diverse"}
CONDS = {"unsw": ["single", "lodo3", "indomain"], "iec104": ["single", "lodo3"], "smd": ["single", "lodo3", "indomain"]}


class Task:
    def __init__(self, dataset, cond):
        if cond not in CONDS[dataset]:
            raise ValueError(f"{dataset} has no condition {cond}")
        self.dataset, self.cond = dataset, cond
        self.names = {"unsw": FEATS19 if cond == "indomain" else FEATS18, "iec104": FEATS18, "smd": FEATS_SMD}[dataset]
        self.d = len(self.names)

    def ckpt(self, family, seed):
        if self.dataset in ("unsw", "iec104"):
            s = UNSW_CONDS[self.cond]
            return os.path.join(ROOT, s["folder"], "results", f"model_{family}_{s['tag']}_seed{seed}.pt")
        return os.path.join(MODELS_DIR, f"smd_{self.cond}", f"model_{family}_seed{seed}.pt")

    def ckpt_new(self, family, seed):
        """Where NEWLY trained models are written (never inside the Paper 1 folders)."""
        ds = "unsw" if self.dataset == "iec104" else self.dataset      # IEC-104 reuses the UNSW source models
        return os.path.join(MODELS_DIR, f"{ds}_{self.cond}", f"model_{family}_seed{seed}.pt")

    def find_ckpt(self, family, seed):
        for p in (self.ckpt(family, seed), self.ckpt_new(family, seed)):
            if os.path.exists(p):
                return p
        return None

    def target(self):
        if self.dataset == "unsw":
            return load_target(self.cond)
        if self.dataset == "iec104":
            z = np.load(os.path.join(DATA_DIR, f"iec104_{IEC_NAME[self.cond]}.npz"))
            return _clip(z["X"]), z["y"].astype(int)
        z = np.load(os.path.join(DATA_DIR, f"smd_g2_{SMD_NAME[self.cond]}.npz"))
        return _clip(z["X_test"]), z["y_test"].astype(int)

    def train_val(self):
        if self.dataset in ("unsw", "iec104"):
            s = UNSW_CONDS[self.cond]; tr, va = [], []
            for e in s["source_envs"]:
                tr.append(_clip(np.load(os.path.join(ROOT, s["folder"], "data", f"train_benign_{e}.npz"))["X"]))
                va.append(_clip(np.load(os.path.join(ROOT, s["folder"], "data", f"val_benign_{e}.npz"))["X"]))
            return np.concatenate(tr), np.concatenate(va)
        z = np.load(os.path.join(DATA_DIR, f"smd_g2_{SMD_NAME[self.cond]}.npz"))
        return _clip(z["X_train"]), _clip(z["X_val"])

    def background(self, n=100, seed=0):
        X, _ = self.train_val()
        return X[np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False)]


def saturation(X, tol=1e-6):
    """Fraction of rows at the +-10 clip bound, per feature."""
    return (np.abs(X) >= 10 - tol).mean(axis=0)


def constant_features(X_train):
    return np.where(X_train.std(axis=0) < 1e-8)[0]
