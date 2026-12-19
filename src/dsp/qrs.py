import numpy as np
from scipy.ndimage import uniform_filter1d


def qrs_bounds(beat, fs=250, pre_s=0.25, frac=0.08):
    """beat: (12, L) mV, R at pre_s. Returns (onset, offset) sample indices."""
    d = np.diff(beat, axis=1) * fs                     # slope, mV/s
    slope = uniform_filter1d(np.sqrt((d ** 2).mean(axis=0)), 3)   # RMS over leads
    r = int(pre_s * fs)
    lo, hi = max(r - int(0.12 * fs), 0), min(r + int(0.16 * fs), len(slope))
    thr = frac * slope[lo:hi].max()
    peak = lo + int(np.argmax(slope[lo:hi]))
    on = peak
    while on > lo and slope[on] > thr: on -= 1
    off = peak
    while off < hi - 1 and slope[off] > thr: off += 1
    return on, off


def qrs_duration_ms(beat, fs=250, pre_s=0.25, frac=0.12):
    on, off = qrs_bounds(beat, fs, pre_s, frac)
    return (off - on) * 1000.0 / fs