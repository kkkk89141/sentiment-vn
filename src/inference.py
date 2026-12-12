"""Unified offline-capable inference API for TF-IDF baselines and PhoBERT.

Guarantees the shared output contract ``{"label": int, "confidence": float | None, "model_name": str}``
across both single-comment and batched CSV predictions, with safe CPU fallback when the
PhoBERT checkpoint or deep-learning dependencies are unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
from sklearn.pipeline import Pipeline

DEFAULT_MODEL_PATH = Path("artifacts/baseline.joblib")
DEFAULT_PHOBERT_DIR = Path("artifacts/phobert_v2_sqrt_balanced_seed123")

LABEL_NAMES_VI: dict[int, str] = {
    0: "Tiêu cực",
    1: "Trung tính",
    2: "Tích cực",
}
LABEL_NAMES_EN: dict[int, str] = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

ModelKey = Literal["baseline", "phobert"]


def load_model(path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load a trained TF-IDF baseline bundle saved by ``src.train_baseline``."""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Chưa có baseline model tại {model_path}. "
            "Hãy chạy `python -m src.train_baseline` trước."
        )

    bundle = joblib.load(model_path)
    if (
        not isinstance(bundle, dict)
        or not isinstance(bundle.get("pipeline"), Pipeline)
        or not isinstance(bundle.get("model_name"), str)
    ):
        raise ValueError(f"Artifact không đúng định dạng baseline: {model_path}")

    return {
        "backend": "baseline",
        "pipeline": bundle["pipeline"],
        "model_name": bundle["model_name"],
        "calibrated": bool(bundle.get("calibrated", hasattr(bundle["pipeline"], "predict_proba"))),
        "fallback_reason": None,
    }


def load_predictor(
    model_key: ModelKey = "baseline",
    *,
    baseline_path: Path = DEFAULT_MODEL_PATH,
    phobert_dir: Path = DEFAULT_PHOBERT_DIR,
    device: str = "cpu",
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Load either ``baseline`` or ``phobert`` with optional automatic fallback to baseline."""
    if model_key == "baseline":
        return load_model(baseline_path)

    if model_key == "phobert":
        try:
            from src.phobert_inference import load_phobert

            bundle = load_phobert(phobert_dir, device=device)
            bundle.setdefault("backend", "phobert")
            bundle["fallback_reason"] = None
            return bundle
        except (FileNotFoundError, ImportError, OSError) as exc:
            if not allow_fallback:
                raise
            fallback_bundle = load_model(baseline_path)
            fallback_bundle["fallback_reason"] = (
                f"Không thể tải PhoBERT tại '{phobert_dir}' ({exc}). "
                "Hệ thống tự động chuyển về Baseline (CPU)."
            )
            return fallback_bundle

    raise ValueError(f"model_key không hợp lệ: {model_key}. Chọn 'baseline' hoặc 'phobert'.")


def _is_phobert_bundle(model: dict[str, Any]) -> bool:
    return model.get("backend") == "phobert" or ("tokenizer" in model and "model" in model)


def predict_detailed(text: str, model: dict[str, Any]) -> dict[str, Any]:
    """Return ``{label, confidence, probs, model_name}`` with full 3-class probabilities.

    Preserves ``predict()``'s strict 3-key contract while providing per-class probabilities
    for rich UI visualizations. ``probs`` is ordered ``[p_neg, p_neu, p_pos]`` or ``None``
    when the underlying model does not support ``predict_proba``.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Vui lòng cung cấp bình luận không rỗng.")

    if _is_phobert_bundle(model):
        from src.phobert_inference import predict_phobert_detailed

        return predict_phobert_detailed(text, model)

    pipeline = model["pipeline"]
    label = int(pipeline.predict([text])[0])
    confidence: float | None = None
    probs_list: list[float] | None = None
    if hasattr(pipeline, "predict_proba"):
        raw_probs = pipeline.predict_proba([text])[0]
        probs_list = [float(p) for p in raw_probs]
        confidence = float(max(probs_list))

    return {
        "label": label,
        "confidence": confidence,
        "probs": probs_list,
        "model_name": str(model["model_name"]),
    }


def predict(text: str, model: dict[str, Any]) -> dict[str, Any]:
    """Return the agreed ``{label, confidence, model_name}`` prediction dict for one comment.

    ``confidence`` is the maximum predicted class probability when supported;
    models without ``predict_proba`` (such as uncalibrated LinearSVC) return ``None``.
    """
    detailed = predict_detailed(text, model)
    return {
        "label": detailed["label"],
        "confidence": detailed["confidence"],
        "model_name": detailed["model_name"],
    }


def predict_batch(
    texts: list[str],
    model: dict[str, Any],
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Predict sentiment for a batch of non-empty comments using the unified output contract."""
    if not texts:
        return []

    cleaned: list[str] = []
    for idx, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Bình luận tại vị trí {idx} bị rỗng.")
        cleaned.append(text)

    model_name = str(model["model_name"])

    if _is_phobert_bundle(model):
        from src.phobert_inference import predict_batch as phobert_predict_batch

        preds, confs = phobert_predict_batch(cleaned, model, batch_size=batch_size)
        return [
            {
                "label": int(lbl),
                "confidence": float(conf),
                "model_name": model_name,
            }
            for lbl, conf in zip(preds, confs)
        ]

    pipeline = model["pipeline"]
    preds = pipeline.predict(cleaned)
    confs: list[float | None]
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(cleaned)
        confs = [float(max(row)) for row in probs]
    else:
        confs = [None] * len(cleaned)

    return [
        {
            "label": int(lbl),
            "confidence": conf,
            "model_name": model_name,
        }
        for lbl, conf in zip(preds, confs)
    ]
