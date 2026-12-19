"""
generate.py - Use the trained CVAE as a "virtual IVB ECG sensor".

AI-ASSISTANCE DISCLOSURE: Written with AI assistance (Claude, Anthropic).

Outputs (in --out):
  beats_ivb.npz           N synthetic 12-lead IVB beats (mV, 250 Hz) + requested QRS
  beats_csv/beat_XXX.csv  each beat as CSV (time_ms + 12 lead columns)
  strips/ivb_XX.{hea,mat} 10 s, 500 Hz, 12-lead synthetic records in WFDB format
                          (same format as the PhysioNet dataset)
  strips_csv/ivb_XX.csv   the same strips as CSV

10 s strips: one latent vector per "patient", a little latent jitter per beat
(beat-to-beat variability), RR intervals drawn around a heart rate of 60-90 bpm
with ~3 % variability; each beat's linear baseline is removed so the gap
between the T-wave end and the next P wave is flat; a 40 Hz low-pass matches
the bandwidth of the training data.

Usage: python src/generate.py [--n 100] [--qrs 120] [--strips 10]
"""
import argparse
import os
import sys

import numpy as np
import scipy.signal as sps
import torch
import wfdb

sys.path.insert(0, os.path.dirname(__file__))
from ivb_ecg.src.stage2.model import CVAE, CLASSES, make_cond  # noqa: E402
from textbook import INDEP, derive_limb  # noqa: E402

FS, PRE_S = 250, 0.25
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CVAE(n_leads=ck.get("n_leads", 12)).to(device); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["scale"]


def synth_beats(model, scale, cls, qrs_ms, temperature=1.0, z=None, device="cpu"):
    """cls: class name; qrs_ms: array (N,). Returns (N, 12, 175) in mV."""
    qrs_ms = np.asarray(qrs_ms, dtype=np.float32)
    c = make_cond(torch.full((len(qrs_ms),), CLASSES.index(cls), device=device),
                  torch.tensor(qrs_ms, device=device))
    with torch.no_grad():
        x = model.decode(z.to(device), c) if z is not None else model.sample(c, temperature)
    x = x.cpu().numpy() * scale
    if x.shape[1] == 8:  # expand 8 learned leads to 12 via the dipole relations
        full = np.zeros((x.shape[0], 12, x.shape[2]), np.float32)
        full[:, INDEP] = x
        x = np.stack([derive_limb(b) for b in full])
    return x


def make_strip(model, scale, qrs_ms, rng, seconds=10, fs_out=500):
    hr = rng.uniform(60, 90)
    rr_mean = 60.0 / hr
    n = int(seconds / rr_mean) + 3
    z0 = torch.randn(1, model.z_dim)
    z = z0 + 0.15 * torch.randn(n, model.z_dim)            # beat-to-beat variability
    beats = synth_beats(model, scale, "IVB", np.full(n, qrs_ms), z=z)  # (n,12,175)
    # remove each beat's linear baseline so its ends sit at 0 mV (isoelectric)
    k = 10
    a0, a1 = beats[..., :k].mean(-1, keepdims=True), beats[..., -k:].mean(-1, keepdims=True)
    ramp = np.linspace(0, 1, beats.shape[-1])
    beats = beats - (a0 + (a1 - a0) * ramp)
    T = int(seconds * FS)
    out = np.full((12, T), np.nan, np.float32)
    pre = int(PRE_S * FS)
    t_r = rng.uniform(0.3, 0.6)
    for b in beats:
        r = int(t_r * FS)
        s, e = r - pre, r - pre + b.shape[1]
        bs, be = max(0, -s), b.shape[1] - max(0, e - T)
        if bs < be:
            out[:, max(s, 0):min(e, T)] = b[:, bs:be]
        t_r += rr_mean * (1 + 0.03 * rng.standard_normal())
        if t_r * FS - pre > T:
            break
    # gaps between T-wave end and next P wave stay at the 0 mV baseline
    out = np.nan_to_num(out)
    # same 40 Hz band limit as the training data (removes small decoder ripple)
    out = sps.sosfiltfilt(sps.butter(4, 40.0, fs=FS, output="sos"), out, axis=1)
    return sps.resample_poly(out, fs_out, FS, axis=1)       # (12, 5000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/cvae.pt")
    ap.add_argument("--out", default="synthetic")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--qrs", type=float, default=120.0, help="requested QRS width in ms")
    ap.add_argument("--strips", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.join(a.out, "beats_csv"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "strips"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "strips_csv"), exist_ok=True)
    model, scale = load(a.model)

    q = np.full(a.n, a.qrs, np.float32)
    X = synth_beats(model, scale, "IVB", q)
    np.savez_compressed(os.path.join(a.out, "beats_ivb.npz"), X=X, qrs_requested=q, fs=FS, leads=np.array(LEADS))
    t_ms = (np.arange(X.shape[2]) / FS - PRE_S) * 1000
    hdr = "time_ms," + ",".join(LEADS)
    for i, b in enumerate(X):
        np.savetxt(os.path.join(a.out, "beats_csv", f"beat_{i:03d}.csv"),
                   np.column_stack([t_ms, b.T]), delimiter=",", header=hdr, comments="", fmt="%.5f")

    for i in range(a.strips):
        s = make_strip(model, scale, a.qrs, rng)
        name = f"ivb_{i:02d}"
        wfdb.wrsamp(name, fs=500, units=["mV"] * 12, sig_name=LEADS, p_signal=s.T.astype(np.float64),
                    fmt=["16"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12,
                    comments=["Dx: 698252002", f"Synthetic IVB (CVAE), requested QRS {a.qrs:.0f} ms"],
                    write_dir=os.path.join(a.out, "strips"))
        np.savetxt(os.path.join(a.out, "strips_csv", name + ".csv"),
                   np.column_stack([np.arange(s.shape[1]) / 500.0, s.T]), delimiter=",",
                   header="time_s," + ",".join(LEADS), comments="", fmt="%.5f")
    print(f"wrote {a.n} beats and {a.strips} strips to {a.out}")


if __name__ == "__main__":
    main()
