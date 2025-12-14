"""
Train an XGBoost classifier on the tabular GTZAN features and export the
artifacts (model + scaler) for use inside the Gradio app.
"""

import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

DATA_PATH = Path("Data/features_3_sec.csv")
MODEL_PATH = Path("models/xgb_tabular.pkl")
CONF_MATRIX_PATH = Path("reports/xgb_confusion_matrix.png")
CONF_MATRIX_PATH.parent.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

LABELS = ["blues","classical","country","disco","hiphop",
          "jazz","metal","pop","reggae","rock"]
LABEL_TO_IDX = {label: idx for idx, label in enumerate(LABELS)}

def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    df = pd.read_csv(csv_path)
    # Kaggle source keeps an index column at position 0; drop if present.
    if "filename" in df.columns:
        df = df.drop(columns=["filename"])
    return df

def prepare_features(df: pd.DataFrame):
    y = df["label"]
    if not set(y.unique()).issubset(LABEL_TO_IDX):
        missing = set(y.unique()) - set(LABEL_TO_IDX)
        raise ValueError(f"Found unexpected labels: {missing}")
    X = df.drop(columns=["label"])
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    y_encoded = y.map(LABEL_TO_IDX).astype(int)
    return X_scaled, y_encoded, scaler, X.columns.tolist()

def train_model(X_train, y_train):
    model = XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model

def plot_confusion(y_true, y_pred):
    y_true_labels = [LABELS[idx] for idx in y_true]
    y_pred_labels = [LABELS[idx] for idx in y_pred]
    matrix = confusion_matrix(y_true_labels, y_pred_labels, labels=LABELS)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
    )
    plt.title("XGBoost Confusion Matrix")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(CONF_MATRIX_PATH)
    plt.close()
    print(f"Saved confusion matrix to {CONF_MATRIX_PATH}")

def main():
    df = load_dataset(DATA_PATH)
    X_scaled, y, scaler, feature_cols = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42, stratify=y
    )
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy (XGBoost): {acc:.5f}")
    plot_confusion(y_test, preds)
    joblib.dump(
        {"model": model, "scaler": scaler, "features": feature_cols, "labels": LABELS},
        MODEL_PATH,
    )
    print(f"Saved model and scaler to {MODEL_PATH}")

if __name__ == "__main__":
    main()
