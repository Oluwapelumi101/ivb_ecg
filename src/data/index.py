"""Build index.parquet: one row per record, labels + path, no signals."""
import sys
from pathlib import Path

import pandas as pd
import wfdb
import warnings; warnings.filterwarnings("ignore", category=UserWarning, module="wfdb")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config


def parse_header(hea_path: Path) -> dict:
    rec_path = hea_path.with_suffix("")          # wfdb wants the path without extension
    h = wfdb.rdheader(str(rec_path))
    meta = {"id": rec_path.name, "path": str(rec_path),
            "fs": h.fs, "n_samples": h.sig_len, "n_leads": h.n_sig}
    for line in h.comments:                      # e.g. "Age: 59", "Dx: 426783006,698252002"
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip().lower()] = val.strip()
    dx = set(meta.get("dx", "").split(","))
    for name, code in config.CLASSES.items():
        meta[f"is_{name}"] = int(code in dx)
    return meta


def build_index() -> pd.DataFrame:
    heas = sorted(config.RAW_DIR.rglob("*.hea"))
    print(f"found {len(heas)} headers")
    rows = []
    for i, p in enumerate(heas):
        try:
            rows.append(parse_header(p))
        except Exception as e:                   # a few records are broken; log and skip
            print(f"skip {p.name}: {e}")
        if i % 5000 == 0:
            print(f"  {i}/{len(heas)}")
    df = pd.DataFrame(rows)
    df["age"] = pd.to_numeric(df.get("age"), errors="coerce")
    return df


if __name__ == "__main__":
    config.DATA_DIR.mkdir(exist_ok=True)
    df = build_index()
    df.to_parquet(config.INDEX_PATH, index=False)
    print(df.head())
    print(df[[c for c in df.columns if c.startswith("is_")]].sum())