"""
preprocess.py - Classical DSP preprocessing for IVB ECG synthesis.

AI-ASSISTANCE DISCLOSURE: This file was written with AI assistance (Claude, Anthropic).
Design decisions made by the student: classical (not learned) filtering,
beat-level synthesis. Filter cut-offs and the beat window follow standard ECG
practice and are explained in the presentation.

Pipeline per record:
  1. Load 12-lead, 10 s, 500 Hz WFDB record (units: mV).
  2. Band-pass 0.5-40 Hz (4th-order Butterworth, zero-phase filtfilt):
       < 0.5 Hz removes baseline wander (breathing, electrode drift)
       > 40 Hz removes muscle noise and the 50 Hz mains hum
  3. 50 Hz notch (IIR) as an explicit mains filter (redundant after 40 Hz LP,
     kept so the effect can be shown on a slide).
  4. R-peak detection on lead II (neurokit2, Pan-Tompkins-style).
  5. Cut each beat from -250 ms to +450 ms around the R peak.
  6. Median beat across all beats in the record (robust to ectopic beats/noise).
  7. Downsample 500 Hz -> 250 Hz (4 ms resolution, enough for QRS timing).

Output: data/beats.npz with X (N, 12, 175) in mV, labels, record ids.

Usage: python src/preprocess.py <path/to/WFDBRecords> [--out data/beats.npz]
"""
import argparse
import os
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.signal as sps
import wfdb
import neurokit2 as nk

FS = 500
FS_OUT = 250
PRE_S, POST_S = 0.25, 0.45
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# SNOMED CT codes (from ConditionNames_SNOMED-CT.csv of the dataset)
IVB = "698252002"
RBBB = "59118001"
LBBB = "164909002"
SR = "426783006"
LABELS = {"NORM": 0, "IVB": 1, "RBBB": 2, "LBBB": 3}

_BP = sps.butter(4, [0.5, 40.0], btype="bandpass", fs=FS, output="sos")
_NOTCH_B, _NOTCH_A = sps.iirnotch(50.0, Q=30.0, fs=FS)


def label_from_dx(codes):
    """Map a record's SNOMED codes to one class, or None to skip it.
    IVB is kept only when no RBBB/LBBB code is present (clean IVB set)."""
    codes = set(codes)
    has_r, has_l = RBBB in codes, LBBB in codes
    if IVB in codes and not (has_r or has_l):
        return "IVB"
    if codes == {SR}:
        return "NORM"
    if has_r and not has_l and IVB not in codes:
        return "RBBB"
    if has_l and not has_r and IVB not in codes:
        return "LBBB"
    return None


def filter_ecg(sig):
    """sig: (T, 12) in mV -> filtered (T, 12)."""
    y = sps.sosfiltfilt(_BP, sig, axis=0)
    y = sps.filtfilt(_NOTCH_B, _NOTCH_A, y, axis=0)
    return y


def median_beat(sig_f):
    """Return the (12, L) median beat at FS_OUT, or a reason string if quality is poor."""
    try:
        _, info = nk.ecg_peaks(sig_f[:, 1], sampling_rate=FS, method="neurokit")
    except Exception:
        return "no R peaks"
    r = np.asarray(info["ECG_R_Peaks"], dtype=int)
    pre, post = int(PRE_S * FS), int(POST_S * FS)
    r = r[(r - pre >= 0) & (r + post <= sig_f.shape[0])]
    if len(r) < 4:
        return "too few beats"
    beats = np.stack([sig_f[i - pre:i + post].T for i in r])  # (B, 12, 350)
    med = np.median(beats, axis=0)
    # quality: beats must agree with the median (correlation on lead II)
    corr = [np.corrcoef(b[1], med[1])[0, 1] for b in beats]
    if np.nanmedian(corr) < 0.8:
        return "low correlation"
    if np.abs(med).max() > 5.0:
        return "amplitude > 5 mV"
    return sps.resample_poly(med, FS_OUT, FS, axis=1).astype(np.float32)


def process(hea_path):
    warnings.filterwarnings("ignore")  # wfdb date-format warnings
    rec_path = hea_path[:-4]
    try:
        hdr = wfdb.rdheader(rec_path)
        dx = next(c for c in hdr.comments if c.startswith("Dx:"))
        lab = label_from_dx(dx[3:].strip().split(","))
        if lab is None:
            return "1 sorting: other label"
        sig = wfdb.rdrecord(rec_path).p_signal
        if sig is None or np.isnan(sig).any() or sig.shape != (5000, 12):
            return "2 load: bad shape/NaN"
        mb = median_beat(filter_ecg(sig))
        if isinstance(mb, str):
            return f"3 QC: {mb} ({lab})"
        return os.path.basename(rec_path), LABELS[lab], mb
    except Exception:
        return "2 load: read error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="data/beats.npz")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    heas = sorted(os.path.join(d, f) for d, _, fs in os.walk(a.root) for f in fs if f.endswith(".hea"))
    print(f"{len(heas)} headers", file=sys.stderr)
    ids, ys, xs = [], [], []
    drops = Counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for n, res in enumerate(ex.map(process, heas, chunksize=64)):
            if isinstance(res, str):
                drops[res] += 1
            else:
                ids.append(res[0]); ys.append(res[1]); xs.append(res[2])
            if n % 5000 == 0:
                print(n, len(ids), file=sys.stderr)
    X, y = np.stack(xs), np.array(ys)
    np.savez_compressed(a.out, X=X, y=y, ids=np.array(ids), fs=FS_OUT,
                        leads=np.array(LEADS), pre_s=PRE_S, labels=np.array(list(LABELS)))
    for k, v in LABELS.items():
        print(k, int((y == v).sum()))
    print("\n--- funnel ---")
    print(f"{len(heas)} recordings")
    left = len(heas)
    for stage in ("1", "2", "3"):
        n = sum(c for k, c in drops.items() if k.startswith(stage))
        left -= n
        print(f"after stage {stage}: -{n} -> {left} left")
    print("\n--- drop reasons ---")
    for k, c in sorted(drops.items()):
        print(f"{c:6d}  {k}")


if __name__ == "__main__":
    main()
