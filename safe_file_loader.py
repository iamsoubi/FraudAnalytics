from io import BytesIO
import chardet
import pandas as pd


def safe_detect_encoding(raw_bytes: bytes) -> str:
    info = chardet.detect(raw_bytes)
    enc = info.get("encoding")
    if not enc:
        return "latin1"
    return enc


def safe_load_csv_from_bytes(raw_bytes: bytes) -> pd.DataFrame:
    enc = safe_detect_encoding(raw_bytes)
    try:
        return pd.read_csv(BytesIO(raw_bytes), encoding=enc, on_bad_lines="skip")
    except Exception:
        return pd.read_csv(BytesIO(raw_bytes), encoding="latin1", on_bad_lines="skip")


def safe_load_csv_from_path(path: str) -> pd.DataFrame:
    with open(path, "rb") as f:
        raw = f.read()
    return safe_load_csv_from_bytes(raw)