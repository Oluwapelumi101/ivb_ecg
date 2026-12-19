"""Classical ECG filtering. All functions take (12, N) arrays in mV."""
import numpy as np
import scipy.signal as sps


def bandpass(x, fs, lo=0.5, hi=40.0, order=4):
    """< lo: baseline wander (breathing, electrode drift). > hi: muscle noise, mains."""
    sos = sps.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x, axis=-1)        # zero-phase: no shift of the QRS


def notch(x, fs, f0=50.0, q=30.0):
    """Explicit mains-hum filter (Europe/China: 50 Hz)."""
    b, a = sps.iirnotch(f0, q, fs=fs)
    return sps.filtfilt(b, a, x, axis=-1)


def clean(x, fs):
    return notch(bandpass(x, fs), fs).astype(np.float32)