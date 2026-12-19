"""Load raw 12-lead signals by record id, with an .npy cache."""
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

warnings.filterwarnings("ignore", category=UserWarning, module="wfdb")


def load_index() -> pd.DataFrame:
    return pd.read_parquet(config.INDEX_PATH)


def load_signal(rec_id: str, path: str) -> np.ndarray:
    """Return (12, 5000) float32 in mV, leads in config.LEADS order."""
    cache = config.SIGNAL_DIR / f"{rec_id}.npy"
    if cache.exists():
        return np.load(cache)
    rec = wfdb.rdrecord(path)
    order = [rec.sig_name.index(l) for l in config.LEADS]
    x = rec.p_signal[:, order].T.astype(np.float32)
    np.save(cache, x)
    return x


def cache_subset(df: pd.DataFrame) -> None:
    config.SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    bad = []
    for i, row in enumerate(df.itertuples()):
        try:
            x = load_signal(row.id, row.path)
            if x.shape != (12, config.FS * 10) or not np.isfinite(x).all():
                bad.append(row.id)
        except Exception as e:
            print(f"skip {row.id}: {e}")
            bad.append(row.id)
        if i % 1000 == 0:
            print(f"  {i}/{len(df)}")
    print(f"done, {len(bad)} bad records")
    pd.Series(bad, name="id").to_csv(config.DATA_DIR / "bad_records.csv", index=False)


if __name__ == "__main__":
    df = load_index()
    cls_cols = [f"is_{c}" for c in config.CLASSES]
    df = df[df[cls_cols].sum(axis=1) >= 1]       # only records in one of our 4 classes
    print(f"caching {len(df)} records")
    cache_subset(df)