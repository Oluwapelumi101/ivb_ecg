from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT.parent / "ecg-arrhythmia-1.0.0" / "a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0" / "WFDBRecords"
DATA_DIR = ROOT / "data"
INDEX_PATH = DATA_DIR / "index.parquet"
SIGNAL_DIR = DATA_DIR / "signals"

FS = 500
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# SNOMED CT codes (see ConditionNames_SNOMED-CT.csv)
CLASSES = {
    "NORM": "426783006",   # sinus rhythm
    "IVB":  "698252002",   # intraventricular block
    "RBBB": "59118001",
    "LBBB": "164909002",
}