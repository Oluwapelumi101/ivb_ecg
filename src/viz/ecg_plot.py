"""Clinical-style 12-lead ECG plot: 3x4 grid + lead II rhythm strip."""
import numpy as np
import matplotlib.pyplot as plt

LAYOUT = [["I", "aVR", "V1", "V4"],
          ["II", "aVL", "V2", "V5"],
          ["III", "aVF", "V3", "V6"]]


def _grid(ax, t0, t1, y0, y1):
    for step, lw in [(0.04, .3), (0.2, .8)]:                       # small / big boxes
        for x in np.arange(t0, t1 + 1e-9, step): ax.axvline(x, c="#f4b6b6", lw=lw, zorder=0)
    for step, lw in [(0.1, .3), (0.5, .8)]:
        for y in np.arange(np.floor(y0), y1 + 1e-9, step): ax.axhline(y, c="#f4b6b6", lw=lw, zorder=0)


def plot_12lead(x, fs, leads, title="", seg_s=2.5):
    """x: (12, N) mV. Returns the figure."""
    idx = {l: i for i, l in enumerate(leads)}
    n_seg = int(seg_s * fs)
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(4, 4, hspace=0.05, wspace=0.0)
    for r, row in enumerate(LAYOUT):
        for c, lead in enumerate(row):
            ax = fig.add_subplot(gs[r, c])
            seg = x[idx[lead], c * n_seg:(c + 1) * n_seg]
            t = np.arange(len(seg)) / fs
            _grid(ax, 0, seg_s, -1.5, 1.5)
            ax.plot(t, seg, c="k", lw=0.8)
            ax.text(0.05, 1.1, lead, fontsize=11, weight="bold")
            ax.set(xlim=(0, seg_s), ylim=(-1.5, 1.5)); ax.axis("off")
    ax = fig.add_subplot(gs[3, :])
    sig = x[idx["II"]]; t = np.arange(len(sig)) / fs
    _grid(ax, 0, t[-1], -1.5, 1.5)
    ax.plot(t, sig, c="k", lw=0.8); ax.text(0.05, 1.1, "II", fontsize=11, weight="bold")
    ax.set(xlim=(0, t[-1]), ylim=(-1.5, 1.5)); ax.axis("off")
    fig.suptitle(title); return fig


def plot_full(xs, fs, leads, title="", labels=None):
    if not isinstance(xs, (list, tuple)): xs = [xs]
    fig, axs = plt.subplots(12, 1, figsize=(16, 20), sharex=True)
    t = np.arange(xs[0].shape[1]) / fs
    for i, ax in enumerate(axs):
        for x, c in zip(xs, ["k", "tab:red"]): ax.plot(t, x[i], c=c, lw=.7)
        ax.set_ylabel(leads[i], rotation=0, labelpad=20); ax.grid(alpha=.3)
    axs[-1].set_xlabel("s"); fig.suptitle(title); return fig