"""Standalone PhoBERT preprocessing, calibration, and inference.

``predict_phobert`` returns the agreed 3-key contract
``{"label": int, "confidence": float, "model_name": str}``;
``predict_phobert_detailed`` additionally returns the full 3-class probability vector
``probs`` for richer UI visualization without breaking the core contract.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from pyvi import ViTokenizer
except ImportError:
    ViTokenizer = None

META_FILENAME = "sentiment_meta.json"


def preprocess_for_phobert(text: str, use_word_segment: bool = True) -> str:
    """Normalize Unicode NFC/whitespace while preserving case, emojis, and negation.

    PhoBERT is cased and pre-trained on word-segmented Vietnamese text (e.g., ``sinh_viên``).
    """
    normalized = " ".join(unicodedata.normalize("NFC", str(text)).split())
    if not use_word_segment:
        return normalized
    if ViTokenizer is None:
        raise ImportError(
            "Thiếu thư viện 'pyvi' để tách từ tiếng Việt cho PhoBERT. "
            "Cài đặt bằng: pip install pyvi"
        )
    return str(ViTokenizer.tokenize(normalized))


def load_phobert(
    model_dir: str | Path,
    *,
    device: str | None = None,
    use_word_segment: bool | None = None,
    max_length: int | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Load a fine-tuned PhoBERT checkpoint bundle saved by ``src.train_phobert``."""
    path = Path(model_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục checkpoint PhoBERT: {path}")

    meta: dict[str, Any] = {}
    meta_path = path / META_FILENAME
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    resolved_seg = (
        use_word_segment
        if use_word_segment is not None
        else bool(meta.get("use_word_segment", True))
    )
    resolved_max_len = (
        max_length if max_length is not None else int(meta.get("max_length", 128))
    )
    resolved_name = model_name or str(meta.get("run_name", path.name))

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True
    )
    model.to(resolved_device)
    model.eval()

    return {
        "backend": "phobert",
        "checkpoint_dir": str(path),
        "model": model,
        "tokenizer": tokenizer,
        "device": resolved_device,
        "use_word_segment": resolved_seg,
        "max_length": resolved_max_len,
        "model_name": resolved_name,
        "temperature": float(meta.get("temperature", 1.0)),
        "calibrated": "temperature" in meta,
        "meta": meta,
    }


@torch.inference_mode()
def predict_phobert_detailed(text: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Predict sentiment and return the full 3-class probability vector ``probs``."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Vui lòng cung cấp bình luận không rỗng.")

    processed = preprocess_for_phobert(text, use_word_segment=bundle["use_word_segment"])
    encoded = bundle["tokenizer"](
        processed,
        truncation=True,
        max_length=bundle["max_length"],
        return_tensors="pt",
    )
    encoded = {k: v.to(bundle["device"]) for k, v in encoded.items()}
    logits = bundle["model"](**encoded).logits
    temperature = float(bundle.get("temperature", 1.0))
    probs = torch.softmax(logits.float() / temperature, dim=-1)[0]
    confidence, label_idx = torch.max(probs, dim=-1)

    return {
        "label": int(label_idx.item()),
        "confidence": float(confidence.item()),
        "probs": [float(p) for p in probs.cpu().tolist()],
        "model_name": bundle["model_name"],
    }


def predict_phobert(text: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Predict sentiment for a single comment using the shared 3-key output schema."""
    detailed = predict_phobert_detailed(text, bundle)
    return {
        "label": detailed["label"],
        "confidence": detailed["confidence"],
        "model_name": detailed["model_name"],
    }


def compute_expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute top-label Expected Calibration Error (ECE) over ``n_bins`` uniform bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0

    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        if low == 0.0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


@torch.inference_mode()
def collect_logits(
    texts: list[str],
    bundle: dict[str, Any],
    batch_size: int = 32,
) -> torch.Tensor:
    """Collect raw unscaled logits in batches for calibration/analysis."""
    processed = [
        preprocess_for_phobert(t, use_word_segment=bundle["use_word_segment"])
        for t in texts
    ]
    device = bundle["device"]
    use_amp = device.startswith("cuda")
    chunks: list[torch.Tensor] = []

    for start in range(0, len(processed), batch_size):
        chunk = processed[start : start + batch_size]
        encoded = bundle["tokenizer"](
            chunk,
            padding=True,
            truncation=True,
            max_length=bundle["max_length"],
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = bundle["model"](**encoded).logits
        chunks.append(logits.detach().float().cpu())

    return torch.cat(chunks, dim=0)


def fit_temperature_scaling(
    texts: list[str],
    labels: list[int],
    bundle: dict[str, Any],
    *,
    batch_size: int = 32,
    return_diagnostics: bool = False,
) -> float | dict[str, float]:
    """Fit one temperature scalar on validation data and persist it in checkpoint metadata."""
    if not texts or len(texts) != len(labels):
        raise ValueError("Temperature scaling cần texts và labels không rỗng, cùng kích thước.")

    logits_tensor = collect_logits(texts, bundle, batch_size=batch_size).clone()
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    labels_np = labels_tensor.numpy()

    probs_before = torch.softmax(logits_tensor, dim=-1).numpy()
    nll_before = float(torch.nn.functional.cross_entropy(logits_tensor, labels_tensor).item())
    ece_before = compute_expected_calibration_error(probs_before, labels_np)

    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.5, max_iter=100)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature).clamp(min=0.05, max=100.0)
        loss = torch.nn.functional.cross_entropy(logits_tensor / temperature, labels_tensor)
        loss.backward()
        return loss

    optimizer.step(_closure)
    fitted_temperature = float(torch.exp(log_temperature).clamp(min=0.05, max=100.0).item())

    probs_after = torch.softmax(logits_tensor / fitted_temperature, dim=-1).numpy()
    nll_after = float(
        torch.nn.functional.cross_entropy(logits_tensor / fitted_temperature, labels_tensor).item()
    )
    ece_after = compute_expected_calibration_error(probs_after, labels_np)

    bundle["temperature"] = fitted_temperature
    bundle["calibrated"] = True
    meta_path = Path(bundle.get("checkpoint_dir", ""))
    path = meta_path / META_FILENAME if meta_path and meta_path.is_dir() else Path("")
    if not path.is_file():
        candidate = Path("artifacts") / bundle["model_name"] / META_FILENAME
        if candidate.is_file():
            path = candidate
    if path.is_file():
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["temperature"] = round(fitted_temperature, 6)
        meta["calibration_method"] = "temperature_scaling"
        meta["calibration_data"] = "UIT-VSFC validation"
        meta["calibration_rows"] = len(texts)
        meta["val_nll_before"] = round(nll_before, 4)
        meta["val_nll_after"] = round(nll_after, 4)
        meta["val_ece_before"] = round(ece_before, 4)
        meta["val_ece_after"] = round(ece_after, 4)
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        bundle["meta"] = meta

    if return_diagnostics:
        return {
            "temperature": fitted_temperature,
            "nll_before": nll_before,
            "nll_after": nll_after,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "n_rows": float(len(texts)),
        }
    return fitted_temperature


@torch.inference_mode()
def predict_batch(
    texts: list[str],
    bundle: dict[str, Any],
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched inference and return ``(y_pred, max_softmax_confidence)`` arrays."""
    logits = collect_logits(texts, bundle, batch_size=batch_size)
    temperature = float(bundle.get("temperature", 1.0))
    probs = torch.softmax(logits / temperature, dim=-1)
    batch_conf, batch_pred = torch.max(probs, dim=-1)
    return batch_pred.numpy().astype(int), batch_conf.numpy().astype(float)
