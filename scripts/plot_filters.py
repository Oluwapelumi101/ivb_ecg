import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, matplotlib.pyplot as plt, scipy.signal as sps
import config
from data.signals import load_index, load_signal
from dsp.filters import clean

df = load_index()
row = df[df.is_IVB == 1].iloc[0]
raw = load_signal(row.id, row.path)
filt = clean(raw, config.FS)
t = np.arange(raw.shape[1]) / config.FS

fig, ax = plt.subplots(2, 1, figsize=(12, 6))
ax[0].plot(t, raw[1], lw=.7, label="raw"); ax[0].plot(t, filt[1], lw=.7, label="filtered")
ax[0].set(title=f"{row.id} lead II", xlabel="s", ylabel="mV"); ax[0].legend()
for sig, lab in [(raw[1], "raw"), (filt[1], "filtered")]:
    f, p = sps.welch(sig, fs=config.FS, nperseg=1024)
    ax[1].semilogy(f, p, label=lab)
ax[1].set(title="Power spectrum", xlabel="Hz"); ax[1].legend()
plt.tight_layout(); plt.show()