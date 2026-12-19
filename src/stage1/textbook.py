"""Stage 1: rule-based textbook IVB ("elastic dominoes").
Take a REAL normal median beat, then:
  1. stretch the QRS in time by s        (slower conduction)
  2. low-pass the stretched QRS at fc    (slurring)
  3. re-derive III, aVR, aVL, aVF        (8 independent leads)
P wave and PR are untouched (atria are fine)."""
import numpy as np
import scipy.signal as sps
from scipy.interpolate import CubicSpline
from dsp.qrs import qrs_bounds


def derive_limb(x):
    x = x.copy(); I, II = x[0], x[1]
    x[2], x[3], x[4], x[5] = II - I, -(I + II) / 2, I - II / 2, II - I / 2
    return x


def textbook_ivb(beat, s=1.5, fc=25.0, fs=250, pre_s=0.25):
    """beat: (12, L) normal median beat, mV, R at pre_s -> (12, L) textbook IVB."""
    L = beat.shape[1]
    on, off = qrs_bounds(beat, fs=fs)
    n_q = off - on + 1
    n_q2 = int(round(n_q * s))

    # 1. stretch the QRS: resample n_q samples onto n_q2 with a smooth spline
    q2 = CubicSpline(np.arange(n_q), beat[:, on:off + 1], axis=1)(np.linspace(0, n_q - 1, n_q2))

    # stretch around the R peak, so the R stays at pre_s like in the real data
    r = int(pre_s * fs)
    new_on = max(r - int(round((r - on) * s)), 0)
    pre = beat[:, on - new_on:on]                       # P wave + PR, shifted left
    post = beat[:, off + 1:] - beat[:, off + 1:off + 2] + q2[:, -1:]   # ST-T, joined without a jump
    y = np.concatenate([pre, q2, post], axis=1)
    y = y[:, :L] if y.shape[1] >= L else np.pad(y, ((0, 0), (0, L - y.shape[1])), mode="edge")

    # 2. low-pass, applied only around the stretched QRS (smooth Tukey blend)
    lp = sps.sosfiltfilt(sps.butter(4, fc, fs=fs, output="sos"), y, axis=1)
    win = np.zeros(L)
    lo, hi = max(new_on - 3, 0), min(new_on + n_q2 + 3, L)
    win[lo:hi] = sps.windows.tukey(hi - lo, 0.3)
    y = win * lp + (1 - win) * y

    # 3. keep the leads physically consistent
    return derive_limb(y).astype(np.float32)