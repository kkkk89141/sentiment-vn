"""Load a trained baseline and predict sentiment for one Vietnamese comment."""

from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

DEFAULT_MODEL_PATH = Path("artifacts/baseline.joblib")


def load_model(path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load a model bundle saved by ``src.train_baseline``."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Chưa có model tại {path}. Hãy chạy python -m src.train_baseline trước."
        )

    bundle = joblib.load(path)
    if (
        not isinstance(bundle, dict)
        or not isinstance(bundle.get("pipeline"), Pipeline)
        or not isinstance(bundle.get("model_name"), str)
    ):
        raise ValueError(f"Artifact không đúng định dạng baseline: {path}")
    return bundle


def predict(text: str, model: dict[str, Any]) -> dict[str, Any]:
    """Return the agreed label/confidence/model_name prediction structure.

    Confidence is the maximum predicted class probability when supported.
    Models without ``predict_proba`` (such as LinearSVC) return ``None``.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Vui lòng cung cấp bình luận không rỗng.")

    pipeline = model["pipeline"]
    label = int(pipeline.predict([text])[0])
    confidence = None
    if hasattr(pipeline, "predict_proba"):
        confidence = float(max(pipeline.predict_proba([text])[0]))

    return {
        "label": label,
        "confidence": confidence,
        "model_name": model["model_name"],
    }