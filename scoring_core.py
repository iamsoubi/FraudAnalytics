from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)

from config_loader import load_config
from llm_client_vertex import llm_classify_transaction
from safe_file_loader import safe_load_csv_from_path

cfg = load_config()


def build_training_text(row: pd.Series) -> str:
    """
    Convert any row into a semantic text string.
    No fixed schema: just serialize all columns.
    """
    parts = [f"{col}: {val}" for col, val in row.items()]
    return " | ".join(parts)


def get_training_df_and_texts() -> Tuple[pd.DataFrame, List[str], List[Dict[str, Any]]]:
    """
    Load training CSV:
      - dataframe
      - semantic texts list
      - row metadata dicts
    """
    path = cfg["paths"]["training_csv"]
    df = safe_load_csv_from_path(path)
    texts: List[str] = []
    meta: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        txt = build_training_text(row)
        texts.append(txt)
        meta.append(row.to_dict())
    return df, texts, meta


def score_dataframe_with_llm(df: pd.DataFrame, instructions: str = "") -> pd.DataFrame:
    """
    Score each row using LLM plus simple anomaly score.
    """
    df = df.copy()
    llm_scores: List[float] = []
    llm_labels: List[int] = []
    llm_reasons: List[str] = []

    for _, row in df.iterrows():
        text = build_training_text(row)
        result = llm_classify_transaction(text, instructions=instructions)
        llm_scores.append(float(result.get("risk_score", 0.5)))
        llm_labels.append(int(result.get("label", 0)))
        llm_reasons.append(str(result.get("reason", "")))

    df["llm_risk_score"] = llm_scores
    df["llm_label"] = llm_labels
    df["llm_reason"] = llm_reasons

    # anomaly_score from "amount" if present
    if "amount" in df.columns:
        try:
            vals = df["amount"].astype(float).values
            if len(vals) > 1:
                mean = np.mean(vals)
                std = np.std(vals) or 1.0
                z = np.abs((vals - mean) / std)
                max_z = z.max() or 1.0
                anomaly = np.clip(z / max_z, 0.0, 1.0)
            else:
                anomaly = np.zeros_like(vals)
        except Exception:
            anomaly = np.zeros(len(df))
        df["anomaly_score"] = anomaly
    else:
        df["anomaly_score"] = 0.5

    df["hybrid_score"] = (
        df["llm_risk_score"].astype(float) + df["anomaly_score"].astype(float)
    ) / 2.0

    return df


def compute_metrics(
    df: pd.DataFrame,
    label_col: str,
    score_col: str,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Compute binary metrics for a given label and score.
    """
    y_true = df[label_col].astype(int).values
    y_score = df[score_col].astype(float).values
    y_pred = (y_score >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    try:
        auc = roc_auc_score(y_true, y_score)
    except Exception:
        auc = None

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
