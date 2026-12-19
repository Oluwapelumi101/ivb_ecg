"""Plot one record as a clinical 12-lead ECG.
  python scripts/run_viz.py --id JS00105
  python scripts/run_viz.py --row 3 --stage raw
  python scripts/run_viz.py --cls IVB --nth 5 --save figures/ivb5.png
"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib.pyplot as plt
import config
from data.signals import load_index, load_signal
from dsp.filters import clean
from viz.ecg_plot import plot_12lead, plot_full

p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--id", help="record id, e.g. JS00105 (stable key)")
g.add_argument("--row", type=int, help="row number in index.parquet")
g.add_argument("--cls", choices=list(config.CLASSES), help="pick from a class")
p.add_argument("--nth", type=int, default=0, help="with --cls: which one")
p.add_argument("--stage", choices=["raw", "clean"], default="clean")
p.add_argument("--save", help="save to file instead of showing")
p.add_argument("--full", action="store_true", help="12 stacked rows, full 10 s")
a = p.parse_args()

df = load_index()
if a.id:    row = df[df.id == a.id].iloc[0]
elif a.cls: row = df[df[f"is_{a.cls}"] == 1].iloc[a.nth]
else:       row = df.iloc[a.row]

x = load_signal(row.id, row.path)
if a.stage == "clean":
    x = clean(x, config.FS)

labels = [c for c in config.CLASSES if row[f"is_{c}"]]
# fig = plot_12lead(x, config.FS, config.LEADS,
#                   title=f"{row.id}  {'/'.join(labels) or 'other'}  age {row.age}  {row.sex}  [{a.stage}]")

title = f"{row.id}  {'/'.join(labels) or 'other'}  age {row.age}  {row.sex}  [{a.stage}]"
plot = plot_full if a.full else plot_12lead
fig = plot(x, config.FS, config.LEADS, title=title)

if a.save:
    fig.savefig(a.save, dpi=150, bbox_inches="tight"); print("saved", a.save)
else:
    plt.show()