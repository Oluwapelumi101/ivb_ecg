import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np, pandas as pd
import config
from data.signals import load_index, load_signal
from dsp.filters import clean
from dsp.beats import median_beat, PRE_S

LABELS = {"NORM": 0, "IVB": 1, "RBBB": 2, "LBBB": 3}


def label(row):
    """One clean class per record, else None (mixed labels are excluded)."""
    dx = set(row.dx.split(","))
    r, l, i = row.is_RBBB, row.is_LBBB, row.is_IVB
    if i and not (r or l): return "IVB"
    if r and not (l or i): return "RBBB"
    if l and not (r or i): return "LBBB"
    if dx == {config.CLASSES["NORM"]}: return "NORM"           # sinus rhythm and nothing else
    return None


df = load_index()
bad = set(pd.read_csv(config.DATA_DIR / "bad_records.csv").id)
df["label"] = df.apply(label, axis=1)
df = df[df.label.notna() & ~df.id.isin(bad)]
print(df.label.value_counts())

ids, ys, xs = [], [], []
for n, row in enumerate(df.itertuples()):
    mb = median_beat(clean(load_signal(row.id, row.path), config.FS))
    if mb is not None:
        ids.append(row.id); ys.append(LABELS[row.label]); xs.append(mb)
    if n % 1000 == 0: print(n, len(ids))

y = np.array(ys)
np.savez_compressed(config.DATA_DIR / "beats.npz", X=np.stack(xs), y=y, ids=np.array(ids),
                    fs=250, leads=np.array(config.LEADS), pre_s=PRE_S, labels=np.array(list(LABELS)))
for k, v in LABELS.items(): print(k, int((y == v).sum()))