"""
Titanic survival prediction model.
THIS IS THE FILE THE AI AGENT MODIFIES.
Best val_auc so far: 0.888954
"""

import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from prepare import get_splits, evaluate


def extract_title(name):
    title = name.split(",")[1].split(".")[0].strip()
    title_map = {
        "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
        "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Major": "Rare",
        "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs", "Don": "Rare",
        "Dona": "Rare", "Lady": "Rare", "the Countess": "Rare",
        "Jonkheer": "Rare", "Sir": "Rare", "Capt": "Rare",
    }
    return title_map.get(title, "Rare")


def build_features(df):
    features = pd.DataFrame(index=df.index)
    features["age"] = df["Age"].fillna(df["Age"].median())
    fare = df["Fare"].fillna(df["Fare"].median())
    features["fare"] = fare
    features["fare_log"] = np.log1p(fare)
    features["sibsp"] = df["SibSp"]
    features["parch"] = df["Parch"]
    features["sex_male"] = (df["Sex"] == "male").astype(int)
    features["pclass_1"] = (df["Pclass"] == 1).astype(int)
    features["pclass_2"] = (df["Pclass"] == 2).astype(int)
    features["embarked_s"] = (df["Embarked"] == "S").astype(int)
    features["embarked_c"] = (df["Embarked"] == "C").astype(int)
    titles = df["Name"].apply(extract_title)
    features["title_mr"] = (titles == "Mr").astype(int)
    features["title_mrs"] = (titles == "Mrs").astype(int)
    features["title_miss"] = (titles == "Miss").astype(int)
    features["title_master"] = (titles == "Master").astype(int)
    features["sex_pclass"] = features["sex_male"] * df["Pclass"]
    return features


def train_model(X_train, y_train):
    model = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.1,
        subsample=0.8, min_samples_leaf=5, random_state=42
    )
    model.fit(X_train, y_train)
    return model, None


def predict(model, scaler, X):
    return model.predict_proba(X)[:, 1]


def main():
    start_time = time.time()
    train_df, val_df, test_df = get_splits()
    X_train = build_features(train_df)
    X_val = build_features(val_df)
    y_train = train_df["Survived"].values
    y_val = val_df["Survived"].values
    model, scaler = train_model(X_train, y_train)
    y_prob = predict(model, scaler, X_val)
    metrics = evaluate(y_val, y_prob)
    elapsed = round(time.time() - start_time, 2)
    metrics["training_seconds"] = elapsed
    metrics["num_features"] = X_train.shape[1]
    metrics["model_type"] = type(model).__name__
    print(f"\n{'='*60}")
    print(f"RESULT: val_auc={metrics['val_auc']}")
    print(f"{'='*60}")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
