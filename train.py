"""
Titanic survival prediction model.

THIS IS THE FILE THE AI AGENT MODIFIES.

The agent can change anything here: features, preprocessing, model choice,
hyperparameters, ensembling strategy, etc. The only constraint is that it
must call prepare.evaluate() to measure performance and print the result
in the expected format.

Current approach: Logistic Regression with basic features.
Current val_auc: (run to find out)
"""

import json
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from prepare import get_splits, evaluate

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw Titanic data into model features."""
    features = pd.DataFrame(index=df.index)

    # Numeric features (fill missing with median)
    features["age"] = df["Age"].fillna(df["Age"].median())
    features["fare"] = df["Fare"].fillna(df["Fare"].median())
    features["sibsp"] = df["SibSp"]
    features["parch"] = df["Parch"]

    # Categorical features
    features["sex_male"] = (df["Sex"] == "male").astype(int)
    features["pclass_1"] = (df["Pclass"] == 1).astype(int)
    features["pclass_2"] = (df["Pclass"] == 2).astype(int)

    # Embarked
    features["embarked_s"] = (df["Embarked"] == "S").astype(int)
    features["embarked_c"] = (df["Embarked"] == "C").astype(int)

    return features


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def train_model(X_train, y_train):
    """Train and return the model."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42,
    )
    model.fit(X_scaled, y_train)

    return model, scaler


def predict(model, scaler, X):
    """Generate probability predictions."""
    X_scaled = scaler.transform(X)
    return model.predict_proba(X_scaled)[:, 1]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    start_time = time.time()

    # Load data
    train_df, val_df, test_df = get_splits()

    # Build features
    X_train = build_features(train_df)
    X_val = build_features(val_df)
    y_train = train_df["Survived"].values
    y_val = val_df["Survived"].values

    # Train
    model, scaler = train_model(X_train, y_train)

    # Evaluate on validation set
    y_prob = predict(model, scaler, X_val)
    metrics = evaluate(y_val, y_prob)

    elapsed = round(time.time() - start_time, 2)
    metrics["training_seconds"] = elapsed
    metrics["num_features"] = X_train.shape[1]
    metrics["model_type"] = type(model).__name__

    # Print results in a parseable format
    print(f"\n{'='*60}")
    print(f"RESULT: val_auc={metrics['val_auc']}")
    print(f"{'='*60}")
    print(json.dumps(metrics, indent=2))

    return metrics


if __name__ == "__main__":
    main()
