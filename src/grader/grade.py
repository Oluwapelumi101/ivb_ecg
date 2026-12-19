"""Grade real, S1 and S2 beats with the 20% SVM grader. One table, one run."""
from pathlib import Path
import sys, json
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/grader"), str(ROOT / "src/stage1"), str(ROOT / "src/stage2")]

import numpy as np, torch
from svm import train_grader, feats, IVB
from textbook import textbook_ivb, derive_limb
from model import CVAE, make_cond
from dsp.qrs import qrs_duration_ms

X_GRADER, N, SEED = 0.2, 300, 0
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)
d = np.load(ROOT / "data/beats.npz"); X, y = d["X"], d["y"]; fs = int(d["fs"])
rank = np.load(ROOT / "data/split_rank.npy")
test = rank >= 0.5

# 1. grader: trained on rank < 0.2 only
g = train_grader(X[rank < X_GRADER], y[rank < X_GRADER])
print("grader params:", g.best_params_)

# 2. S1: textbook IVB from real NORM beats the grader never saw
norm_src = rng.choice(np.where((y == 0) & test)[0], N, replace=False)
S1 = np.stack([textbook_ivb(X[i], fs=fs) for i in norm_src])

# 3. S2: cVAE IVB, QRS condition drawn from real IVB widths on the cVAE side
ck = torch.load(ROOT / "models_split/cvae.pt", map_location="cpu", weights_only=False)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = CVAE(n_leads=ck["n_leads"]); m.load_state_dict(ck["state_dict"]); m.to(dev).eval()
ivb_side = np.where((y == IVB) & (rank >= X_GRADER))[0]
q_real = np.array([qrs_duration_ms(X[i], fs=fs, frac=0.08) for i in ivb_side], np.float32)
q = torch.tensor(rng.choice(q_real, N), device=dev)
c = make_cond(torch.full((N,), IVB, device=dev), q)
x8 = m.sample(c).cpu().numpy() * ck["scale"]
S2 = np.zeros((N, 12, x8.shape[2]), np.float32)
S2[:, ck["indep"]] = x8
S2 = np.stack([derive_limb(b) for b in S2])

# 4. grade
def row(name, B):
    p = g.predict(feats(B))
    qm = np.median([qrs_duration_ms(b, fs=fs) for b in B])
    return dict(set=name, n=len(B), called_IVB=round(100 * p.mean(), 1), qrs_median_ms=float(qm))

rows = [row("real IVB (test)", X[test & (y == IVB)]),
        row("real non-IVB (test)", X[test & (y != IVB)]),
        row("S1 textbook", S1),
        row("S2 cVAE", S2)]
for r in rows: print(f"{r['set']:22s} n={r['n']:5d}  called IVB {r['called_IVB']:5.1f}%  QRS {r['qrs_median_ms']:.0f} ms")
json.dump(rows, open(ROOT / "results/grade.json", "w"), indent=1)
np.savez_compressed(ROOT / "synthetic/s1_s2_graded.npz", S1=S1, S2=S2, q_cond=q.cpu().numpy())

print("\nS1 stretch sweep")
for s in [1.0, 1.1, 1.2, 1.3, 1.5]:
    B = np.stack([textbook_ivb(X[i], s=s, fs=fs) for i in norm_src])
    r = row(f"S1 s={s}", B)
    print(f"s={s:.1f}  called IVB {r['called_IVB']:5.1f}%  QRS {r['qrs_median_ms']:.0f} ms")