"""Stage 2: train the conditional VAE on the cVAE side of the split.
Grader owns rank < grader_x (never seen here). Last 10% of ranks = loss monitoring only.
Usage: python src/stage2/train.py [--epochs 150] [--out models_split]"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).parent)]

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
# from ivb_ecg.src.stage2.model import CVAE, make_cond, vae_loss
from model import CVAE, make_cond, vae_loss

from dsp.qrs import qrs_duration_ms

INDEP = [0, 1, 6, 7, 8, 9, 10, 11]          # I, II, V1-V6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/beats.npz"))
    ap.add_argument("--rank", default=str(ROOT / "data/split_rank.npy"))
    ap.add_argument("--out", default=str(ROOT / "models_split"))
    ap.add_argument("--grader_x", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # data
    d = np.load(a.data)
    X, y = d["X"], d["y"]
    fs = int(d["fs"])
    qrs = np.array([qrs_duration_ms(b, fs=fs, frac=0.08) for b in X], np.float32)  # all 12 leads
    X = X[:, INDEP]
    scale = X.std(axis=(0, 2), keepdims=True).astype(np.float32)
    Xs = X / scale

    # split
    rank = np.load(a.rank)
    cvae = rank >= a.grader_x
    val = rank >= 0.9
    train = cvae & ~val
    np.save(out / "train_mask.npy", train); np.save(out / "val_mask.npy", val)
    print(f"cVAE train {train.sum()} (IVB {(y[train] == 1).sum()}), val {val.sum()}, "
          f"grader-only {(~cvae).sum()}", flush=True)

    def ds(m):
        return TensorDataset(torch.tensor(Xs[m]), torch.tensor(y[m]).long(), torch.tensor(qrs[m]))
    tr, va = ds(train), ds(val)

    # balanced sampling: IVB seen as often as NORM
    counts = np.bincount(y[train])
    w = 1.0 / counts[y[train]]
    sampler = WeightedRandomSampler(torch.tensor(w), num_samples=len(w), replacement=True)
    dl = DataLoader(tr, batch_size=a.bs, sampler=sampler, drop_last=True)
    dlv = DataLoader(va, batch_size=512)

    # train
    dev = torch.device(a.device)
    model = CVAE(n_leads=X.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    hist = []
    for ep in range(a.epochs):
        beta = a.beta * min(1.0, ep / max(1, a.warmup))          # KL warm-up
        model.train(); tl = []
        for xb, yb, qb in dl:
            xb, c = xb.to(dev), make_cond(yb.to(dev), qb.to(dev))
            xhat, mu, lv = model(xb, c)
            loss, rec, kl = vae_loss(xhat, xb, mu, lv, beta)
            opt.zero_grad(); loss.backward(); opt.step()
            tl.append([loss.item(), rec.item(), kl.item()])
        sched.step()
        model.eval(); vl = []
        with torch.no_grad():
            for xb, yb, qb in dlv:
                xb, c = xb.to(dev), make_cond(yb.to(dev), qb.to(dev))
                xhat, mu, lv = model(xb, c)
                vl.append([t.item() for t in vae_loss(xhat, xb, mu, lv, a.beta)])
        t, v = np.mean(tl, 0), np.mean(vl, 0)
        hist.append(dict(epoch=ep, beta=beta, train_loss=t[0], train_rec=t[1], train_kl=t[2],
                         val_loss=v[0], val_rec=v[1], val_kl=v[2]))
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"ep {ep:3d} beta {beta:.2f} train rec {t[1]:.1f} kl {t[2]:.1f} | "
                  f"val rec {v[1]:.1f} kl {v[2]:.1f}", flush=True)
            torch.save({"state_dict": model.state_dict(), "scale": scale, "args": vars(a),
                        "n_leads": X.shape[1], "indep": INDEP}, out / "cvae.pt")   # checkpoint

    json.dump(hist, open(out / "history.json", "w"))
    print("done ->", out / "cvae.pt")


if __name__ == "__main__":
    main()