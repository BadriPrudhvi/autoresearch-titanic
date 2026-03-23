"""
Data preparation and evaluation utilities for Titanic autoresearch.

THIS FILE IS READ-ONLY. The AI agent must not modify it.
It provides:
  - download_data(): fetches the Titanic dataset
  - get_splits(): returns train/val/test DataFrames with a fixed random seed
  - evaluate(y_true, y_prob): computes the official evaluation metric (AUC-ROC)
"""

import os
import ssl
import hashlib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

# ---------------------------------------------------------------------------
# Constants (do not change)
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
RANDOM_SEED = 42
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def download_data() -> pd.DataFrame:
    """Load Titanic dataset. Downloads from GitHub if not cached locally."""
    DATA_DIR.mkdir(exist_ok=True)
    csv_path = DATA_DIR / "titanic.csv"

    if not csv_path.exists():
        url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
        print(f"Downloading Titanic dataset from {url}...")
        try:
            # Try with SSL verification first
            df = pd.read_csv(url)
        except Exception:
            # Fallback: disable SSL verification (common on macOS with Python.org install)
            import urllib.request
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            response = urllib.request.urlopen(url, context=ctx)
            df = pd.read_csv(response)
        df.to_csv(csv_path, index=False)
        print(f"Saved to {csv_path} ({len(df)} rows)")
    else:
        df = pd.read_csv(csv_path)

    return df


def get_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns (train_df, val_df, test_df) with a fixed random seed.
    The split is always the same so experiments are comparable.
    """
    df = download_data()

    # First split: separate test set
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=df["Survived"]
    )

    # Second split: separate validation from training
    adjusted_val_size = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=adjusted_val_size, random_state=RANDOM_SEED, stratify=train_val["Survived"]
    )

    print(f"Data splits: train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """
    Compute evaluation metrics. The primary metric is AUC-ROC.

    Args:
        y_true: ground truth labels (0 or 1)
        y_prob: predicted probabilities for class 1

    Returns:
        dict with metrics. 'val_auc' is the primary metric used to decide
        whether to keep or discard an experiment.
    """
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "val_auc": round(roc_auc_score(y_true, y_prob), 6),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "num_samples": len(y_true),
        "positive_rate": round(y_true.mean(), 4),
    }

    return metrics


# ---------------------------------------------------------------------------
# Fingerprint (for verifying data integrity)
# ---------------------------------------------------------------------------
def data_fingerprint() -> str:
    """Return a hash of the dataset to verify integrity."""
    df = download_data()
    content = df.to_csv(index=False).encode()
    return hashlib.md5(content).hexdigest()[:12]


if __name__ == "__main__":
    train, val, test = get_splits()
    print(f"\nDataset fingerprint: {data_fingerprint()}")
    print(f"\nTarget distribution:")
    print(f"  Train: {train['Survived'].mean():.3f} positive rate")
    print(f"  Val:   {val['Survived'].mean():.3f} positive rate")
    print(f"  Test:  {test['Survived'].mean():.3f} positive rate")
    print(f"\nColumns: {list(train.columns)}")
    print(f"\nSample row:\n{train.iloc[0].to_dict()}")
