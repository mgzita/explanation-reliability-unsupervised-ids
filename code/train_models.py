"""
train_models.py -- trains the models that do not exist yet, with the Paper 1 training code and settings.

Settings are identical to Paper 1: Adam lr 1e-3, batch 256, up to 100 epochs, ReduceLROnPlateau(patience 5,
factor 0.5), early stopping patience 10 on CLEAN validation loss, Huber loss for AE and DAE, DAE input noise
SD 0.1, Deep SVDD centre = mean embedding of the first 10,000 training rows, weight decay 1e-6 for Deep SVDD.
The normalizing flow (6 affine coupling layers, 64 hidden units) uses the same optimizer, schedule and
early stopping with the mean negative log-likelihood as loss and gradient clipping at 5.

An existing checkpoint (Paper 1 folders or models\\) is never overwritten: the job is skipped.
New checkpoints are written to  <EXPL_ROOT>\\models\\<dataset>_<condition>\\model_<family>_seed<seed>.pt
in the Paper 1 format {"state","center","p1","p99","tau"}.

Examples (run from the code folder, $env:KMP_DUPLICATE_LIB_OK="TRUE"):
    python train_models.py --dataset unsw --cond indomain --families ae svdd --seeds 42 123 456 789 999
    python train_models.py --dataset unsw --cond single lodo3 indomain --families flow
    python train_models.py --dataset smd --cond single lodo3 indomain --families ae dae svdd flow
Smoke test:  add  --max-rows 5000 --max-epochs 2
IEC-104 needs no training of its own: it uses the UNSW single and lodo3 models.
"""
import argparse, os, time
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
import p2common as c

BATCH, LR, EPOCHS, PATIENCE, NOISE_STD, WD = 256, 1e-3, 100, 10, 0.1, 1e-6


def train(family, Xtr, Xva, seed, max_epochs):
    torch.manual_seed(seed); np.random.seed(seed)
    Xt, Xv = torch.FloatTensor(Xtr), torch.FloatTensor(Xva)
    d = Xt.shape[1]; center = None
    if family == "svdd":
        model = c.SVDDNet(d); opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
        model.eval()
        with torch.no_grad():
            center = model(Xt[:10000]).mean(0).detach()
        loss_fn = lambda x, tm=False: ((model(x) - center) ** 2).mean()
    elif family in ("ae", "dae"):
        model = c.AE(d); opt = torch.optim.Adam(model.parameters(), lr=LR); crit = nn.HuberLoss(delta=1.0)
        def loss_fn(x, tm=False):
            inp = torch.clamp(x + torch.randn_like(x) * NOISE_STD, -10, 10) if (family == "dae" and tm) else x
            return crit(model(inp), x)
    elif family == "flow":
        model = c.Flow(d); opt = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = lambda x, tm=False: -model.log_prob(x).mean()
    else:
        raise ValueError(family)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    best, pat, state = float("inf"), 0, None
    for ep in range(max_epochs):
        model.train(); idx = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH):
            loss = loss_fn(Xt[idx[i:i + BATCH]], True)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(); loss.backward()
            if family == "flow":
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(Xv, False).item()
        sched.step(vl)
        if vl < best:
            best, pat, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= PATIENCE:
                print(f"    early stop at epoch {ep + 1}"); break
    if state is None:
        raise RuntimeError("no finite validation loss; training failed")
    model.load_state_dict(state)
    return model, center


def calibrate(scorer, Xtr, Xva, seed):
    sub = Xtr[np.random.default_rng(seed).choice(len(Xtr), size=min(50000, len(Xtr)), replace=False)]
    s = c.scores(scorer, sub); p1, p99 = float(np.percentile(s, 1)), float(np.percentile(s, 99))
    vn = (c.scores(scorer, Xva) - p1) / (p99 - p1 + 1e-8)
    return p1, p99, float(np.percentile(vn, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["unsw", "smd"])
    ap.add_argument("--cond", nargs="+", required=True, choices=["single", "lodo3", "indomain"])
    ap.add_argument("--families", nargs="+", required=True, choices=["ae", "dae", "svdd", "flow"])
    ap.add_argument("--seeds", nargs="+", type=int, default=c.SEEDS5)
    ap.add_argument("--max-rows", type=int, default=0, help="smoke test only")
    ap.add_argument("--max-epochs", type=int, default=EPOCHS)
    a = ap.parse_args()
    for cond in a.cond:
        t = c.Task(a.dataset, cond)
        Xtr, Xva = t.train_val(); Xte, yte = t.target()
        if a.max_rows:
            Xtr, Xva = Xtr[:a.max_rows], Xva[:a.max_rows // 5]
        for fam in a.families:
            for seed in a.seeds:
                if t.find_ckpt(fam, seed):
                    print(f"[skip] {a.dataset}/{cond}/{fam}/seed{seed} (exists)"); continue
                t0 = time.time(); print(f"[train] {a.dataset}/{cond}/{fam}/seed{seed}  train={len(Xtr)} val={len(Xva)} d={t.d}")
                model, center = train(fam, Xtr, Xva, seed, a.max_epochs)
                out = t.ckpt_new(fam, seed); os.makedirs(os.path.dirname(out), exist_ok=True)
                tmp = {"state": model.state_dict(), "center": center, "p1": 0.0, "p99": 1.0, "tau": 0.0}
                torch.save(tmp, out)
                sc, _ = c.make_scorer(fam, out, t.d)                        # strict reload of what was just written
                p1, p99, tau = calibrate(sc, Xtr, Xva, seed)
                tmp.update(p1=p1, p99=p99, tau=tau); torch.save(tmp, out)
                s = c.scores(sc, Xte)
                auc = roc_auc_score(yte, np.nan_to_num(s))
                with open(os.path.join(os.path.dirname(out), "training_log.csv"), "a") as f:
                    f.write(f"{fam},{seed},{len(Xtr)},{auc:.5f},{(~np.isfinite(s)).sum()}\n")
                print(f"    target AUROC={auc:.4f}  non-finite scores={(~np.isfinite(s)).sum()}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
