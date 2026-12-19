# IVB ECG synthesis (conditional VAE)

DSP course project: pathology-specific synthesis of 12-lead ECGs for
**intraventricular block (IVB)**, SNOMED CT 698252002, from the PhysioNet
`ecg-arrhythmia` 1.0.0 database (Chapman-Shaoxing / Ningbo).

> **AI-assistance disclosure.** The code in `src/` was written with AI assistance
> (Claude, Anthropic). The student made the design decisions: classical DSP filtering,
> beat-level synthesis, a conditional VAE, and conditioning on class plus QRS width.
> Each file's header repeats this.

## Pipeline

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `src/preprocess.py` | 0.5-40 Hz band-pass + 50 Hz notch, R peaks on lead II, median beat per record (12 x 175 @ 250 Hz) |
| 2 | `src/train.py` | Trains the CVAE on NORM / IVB / RBBB / LBBB beats, conditioned on class + QRS width. Learns the 8 independent leads (I, II, V1-V6); III, aVR, aVL, aVF are derived (Einthoven/Goldberger) |
| 1b | `src/textbook.py`, `src/textbook_eval.py` | Stage 1: rule-based textbook IVB (QRS stretch + low-pass of a real normal beat) and its parameter sweep |
| 3b | `src/stage2_demo.py` | Label-flip demo and Stage 1 vs Stage 2 comparison |
| 3 | `src/generate.py` | Synthetic IVB beats (CSV/NPZ) and 10 s 12-lead strips (WFDB + CSV) |
| 4 | `src/evaluate.py` | QRS control, QRS distributions, per-lead morphology, memorisation, TSTR, loss curves |

`src/qrs.py` holds the QRS-width estimator used for both real and synthetic beats.

## Run it on your laptop (Windows / Linux, RTX 5060)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
# RTX 50-series GPUs need a CUDA 12.8+ PyTorch build:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy scipy matplotlib wfdb neurokit2 scikit-learn
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Download and unzip the dataset (2.3 GB) from
https://physionet.org/content/ecg-arrhythmia/1.0.0/, then:

```bash
python src/preprocess.py <unzipped>/WFDBRecords --out data/beats.npz   # ~1-5 min
python src/train.py --epochs 150                                       # ~1-2 min on GPU
python src/generate.py --n 100 --qrs 120 --strips 10
python src/evaluate.py
```

`data/beats.npz` is included, so you can skip the download and start at `train.py`.
`train.py` uses the GPU automatically when available (`--device cpu` to force CPU).
