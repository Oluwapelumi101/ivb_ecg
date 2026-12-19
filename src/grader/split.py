"""One-time stratified split: every beat gets a rank in [0,1) within its class."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "data/beats.npz")
y = d["y"]

rng = np.random.default_rng(42)
rank = np.empty(len(y))
for c in np.unique(y):
    idx = np.where(y == c)[0]
    rng.shuffle(idx)
    rank[idx] = np.arange(len(idx)) / len(idx)

np.save(ROOT / "data/split_rank.npy", rank)
for c, name in enumerate(d["labels"]):
    m = y == c
    print(f"{name:5s} n={m.sum():5d}  test(>=0.5)={(m & (rank >= .5)).sum()}")