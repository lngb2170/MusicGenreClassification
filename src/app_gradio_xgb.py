"""
Gradio app to run inference with the tabular XGBoost model trained on
`features_3_sec.csv`. Upload a CSV with the same feature columns or an
audio clip; the app will extract the required features and predict the genre.
"""

import io
from pathlib import Path
from typing import Dict, List, Tuple

import gradio as gr
import joblib
import librosa
import numpy as np
import pandas as pd

ARTIFACT_PATH = Path("models/xgb_tabular.pkl")


def load_artifacts(path: Path = ARTIFACT_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find model artifacts at {path}. Run train_ml_csv.py first."
        )
    bundle = joblib.load(path)
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]
    labels = bundle["labels"]
    return model, scaler, features, labels


model, scaler, FEATURE_NAMES, LABELS = load_artifacts()


def _read_csv(file_obj) -> pd.DataFrame:
    if hasattr(file_obj, "name"):
        return pd.read_csv(file_obj.name)
    if isinstance(file_obj, bytes):
        return pd.read_csv(io.BytesIO(file_obj))
    raise ValueError("Unsupported file object; please upload a CSV file.")


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "label" in df.columns:
        df = df.drop(columns=["label"])
    missing = [col for col in FEATURE_NAMES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[FEATURE_NAMES]
    return df


def extract_features(audio_path: str, sr: int = 22050) -> Dict[str, float]:
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    if y.size == 0:
        raise ValueError("Audio file is empty.")

    features: Dict[str, float] = {"length": float(len(y))}
    stft = np.abs(librosa.stft(y))
    chroma_stft = librosa.feature.chroma_stft(S=stft, sr=sr)
    rms = librosa.feature.rms(y=y)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
    harmony = librosa.effects.harmonic(y)
    perceptr = librosa.effects.percussive(y)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

    stats = {
        "chroma_stft": chroma_stft,
        "rms": rms,
        "spectral_centroid": spectral_centroid,
        "spectral_bandwidth": spectral_bandwidth,
        "rolloff": rolloff,
        "zero_crossing_rate": zero_crossing_rate,
    }

    for name, value in stats.items():
        features[f"{name}_mean"] = float(np.mean(value))
        features[f"{name}_var"] = float(np.var(value))

    features["harmony_mean"] = float(np.mean(harmony))
    features["harmony_var"] = float(np.var(harmony))
    features["perceptr_mean"] = float(np.mean(perceptr))
    features["perceptr_var"] = float(np.var(perceptr))
    if np.ndim(tempo) > 0:
        features["tempo"] = float(np.asarray(tempo).item())
    else:
        features["tempo"] = float(tempo)

    for idx in range(mfcc.shape[0]):
        coeff = mfcc[idx]
        features[f"mfcc{idx+1}_mean"] = float(np.mean(coeff))
        features[f"mfcc{idx+1}_var"] = float(np.var(coeff))

    missing = [col for col in FEATURE_NAMES if col not in features]
    if missing:
        raise ValueError(
            "Extracted features missing required columns. "
            f"Missing: {missing[:5]}..."
        )

    return features


def _predict_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    scaled = scaler.transform(df)
    probs = model.predict_proba(scaled)
    pred_idx = probs.argmax(axis=1)
    pred_labels = [LABELS[idx] for idx in pred_idx]
    confidences = probs.max(axis=1)
    prob_cols = [f"prob_{label}" for label in LABELS]
    prob_df = pd.DataFrame(probs, columns=prob_cols)
    result = pd.DataFrame(
        {
            "predicted_label": pred_labels,
            "confidence": confidences,
        }
    )
    result = pd.concat([result, prob_df], axis=1)
    return result, probs


def predict_tabular(audio_file, csv_file):
    rows: List[pd.DataFrame] = []
    messages: List[str] = []
    top5_dict: Dict[str, float] | None = None

    if audio_file:
        features = extract_features(audio_file)
        audio_df = pd.DataFrame([features])[FEATURE_NAMES]
        rows.append(audio_df)
        messages.append("Audio clip → 1 row")

    if csv_file:
        df = _read_csv(csv_file)
        df = prepare_dataframe(df)
        rows.append(df)
        messages.append(f"CSV rows → {len(df)} row(s)")

    if not rows:
        return (
            "Upload an audio clip or a CSV with the required features.",
            pd.DataFrame(),
            {},
        )

    combined = pd.concat(rows, ignore_index=True)
    predictions, probs = _predict_dataframe(combined)
    # Show a Gradio-style top-5 probability dict for the first row (if any)
    first_probs = probs[0]
    pairs = sorted(zip(LABELS, first_probs), key=lambda x: x[1], reverse=True)
    top5_dict = {label: float(prob) for label, prob in pairs[:5]}
    status = "; ".join(messages)
    return status, predictions, top5_dict


iface = gr.Interface(
    fn=predict_tabular,
    inputs=[
        gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Record or Upload Audio",
        ),
        gr.File(file_types=[".csv"], label="Upload CSV (feature rows)"),
    ],
    outputs=[
        gr.Textbox(label="Status"),
        gr.Dataframe(
            headers=["predicted_label", "confidence", *[f"prob_{lbl}" for lbl in LABELS]],
            label="Predictions (with per-class probabilities)",
        ),
        gr.Label(num_top_classes=5, label="Top-5 (row 1)"),
    ],
    title="Music Genre Classification — XGBoost (Audio or Tabular)",
    description=(
        "Upload an audio clip (we extract the same features as features_3_sec.csv) "
        "or upload precomputed rows from the CSV. Predictions are generated with the "
        "trained XGBoost model."
    ),
)


if __name__ == "__main__":
    iface.launch()

