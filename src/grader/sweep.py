from pathlib import Path
import sys, json
import numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from svm import train_grader, feats, IVB

d = np.load(ROOT / "data/beats.npz"); X, y = d["X"], d["y"]
rank = np.load(ROOT / "data/split_rank.npy")
test = rank >= 0.5
yt = y[test] == IVB

rows = []
for x in [0.1, 0.2, 0.3, 0.4, 0.5]:
    tr = rank < x
    g = train_grader(X[tr], y[tr])
    p = g.predict(feats(X[test]))
    r = dict(x=x, n_ivb_train=int((y[tr] == IVB).sum()), **g.best_params_,
             bal_acc=balanced_accuracy_score(yt, p),
             ivb_called_ivb=recall_score(yt, p),            # real IVB correctly called IVB
             rest_called_rest=recall_score(~yt, ~p))        # non-IVB correctly called not-IVB
    rows.append(r); print(r)

(ROOT / "results").mkdir(exist_ok=True)
json.dump(rows, open(ROOT / "results/grader_sweep.json", "w"), indent=1)
xs = [r["x"] * 100 for r in rows]
for k in ["bal_acc", "ivb_called_ivb", "rest_called_rest"]:
    plt.plot(xs, [r[k] for r in rows], "o-", label=k)
plt.xlabel("grader training share (%)"); plt.ylabel("score on fixed test block")
plt.legend(); plt.grid(alpha=.3); plt.savefig(ROOT / "figures/grader_sweep.png", dpi=150); plt.show()