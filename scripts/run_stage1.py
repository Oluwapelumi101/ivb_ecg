"""Overlay one real normal beat and its Stage-1 textbook IVB version."""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "src" / "stage1")]
import numpy as np, matplotlib.pyplot as plt
import config
from textbook import textbook_ivb
from dsp.qrs import qrs_duration_ms as qrs_ms


p = argparse.ArgumentParser()
p.add_argument("--k", type=int, default=0, help="which normal beat")
p.add_argument("--s", type=float, default=1.5)
p.add_argument("--fc", type=float, default=25.0)
a = p.parse_args()

d = np.load(ROOT / "data" / "beats.npz")
X, y, fs = d["X"], d["y"], int(d["fs"])
beat = X[np.where(y == 0)[0][a.k]]
ivb = textbook_ivb(beat, s=a.s, fc=a.fc)
t = (np.arange(beat.shape[1]) / fs - 0.25) * 1000

fig, axs = plt.subplots(3, 4, figsize=(16, 9), sharex=True)
for i, ax in enumerate(axs.T.flat):
    ax.plot(t, beat[i], color="black", lw=1.2, label="normal")
    ax.plot(t, ivb[i], color="#E6B800", lw=1.8, label="textbook IVB")
    ax.set_title(config.LEADS[i]); ax.grid(alpha=.3)
axs[0, 0].legend()
fig.suptitle(f"Stage 1: s={a.s}, fc={a.fc} Hz   QRS {qrs_ms(beat, fs):.0f} → {qrs_ms(ivb, fs):.0f} ms")
for ax in axs[-1]: ax.set_xlabel("ms from R")
plt.tight_layout(); plt.show()