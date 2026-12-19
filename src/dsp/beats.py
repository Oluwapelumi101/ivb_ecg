import numpy as np
import scipy.signal as sps
import neurokit2 as nk

PRE_S, POST_S = 0.25, 0.45


def median_beat(x, fs=500, fs_out=250):
    """x: filtered (12, N) mV -> (12, 175) median beat at fs_out, or None if poor quality."""
    try:
        _, info = nk.ecg_peaks(x[1], sampling_rate=fs)          # R peaks on lead II
    except Exception:
        return None
    r = np.asarray(info["ECG_R_Peaks"], int)
    pre, post = int(PRE_S * fs), int(POST_S * fs)
    r = r[(r - pre >= 0) & (r + post <= x.shape[1])]           # drop beats cut by the edges
    if len(r) < 4:
        return None
    beats = np.stack([x[:, i - pre:i + post] for i in r])      # (B, 12, 350)
    med = np.median(beats, axis=0)                             # robust to odd beats
    corr = [np.corrcoef(b[1], med[1])[0, 1] for b in beats]
    if np.nanmedian(corr) < 0.8 or np.abs(med).max() > 5.0:    # quality gate
        return None
    return sps.resample_poly(med, fs_out, fs, axis=1).astype(np.float32)