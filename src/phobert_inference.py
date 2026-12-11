"""Standalone PhoBERT preprocessing and inference matching the shared predict() contract.

Returns ``{"label": int, "confidence": float, "model_name": str}`` so Member A can
plug PhoBERT into ``src/inference.py`` and ``app.py`` without coupling to training code.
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
def predict_phobert(text: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Predict sentiment for a single comment using the shared output schema."""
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
    probs = torch.softmax(logits / temperature, dim=-1)[0]
    confidence, label_idx = torch.max(probs, dim=-1)

    return {
        "label": int(label_idx.item()),
        "confidence": float(confidence.item()),
        "model_name": bundle["model_name"],
    }


def fit_temperature_scaling(
    texts: list[str],
    labels: list[int],
    bundle: dict[str, Any],
) -> float:
    """Fit one temperature scalar on validation data and persist it in checkpoint metadata."""
    if not texts or len(texts) != len(labels):
        raise ValueError("Temperature scaling cần texts và labels không rỗng, cùng kích thước.")

    logits: list[torch.Tensor] = []
    for text in texts:
        processed = preprocess_for_phobert(text, use_word_segment=bundle["use_word_segment"])
        encoded = bundle["tokenizer"](
            processed,
            truncation=True,
            max_length=bundle["max_length"],
            return_tensors="pt",
        )
        encoded = {key: value.to(bundle["device"]) for key, value in encoded.items()}
        logits.append(bundle["model"](**encoded).logits.detach().float().cpu()[0])

    logits_tensor = torch.stack(logits)
    labels_tensor = torch.tensor(labels, dtype=torch.long)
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

    bundle["temperature"] = fitted_temperature
    bundle["calibrated"] = True
    meta_path = Path(bundle.get("checkpoint_dir", ""))
    if meta_path and meta_path.is_dir():
        path = meta_path / META_FILENAME
    else:
        path = Path("")
    if not path.is_file():
        for candidate in (Path("artifacts") / bundle["model_name"],):
            if candidate.is_dir():
                path = candidate / META_FILENAME
                break
    if path.is_file():
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["temperature"] = fitted_temperature
        meta["calibration_method"] = "temperature_scaling"
        meta["calibration_data"] = "UIT-VSFC validation"
        meta["calibration_rows"] = len(texts)
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        bundle["meta"] = meta
    return fitted_temperature


@torch.inference_mode()
def predict_batch(
    texts: list[str],
    bundle: dict[str, Any],
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched inference and return ``(y_pred, max_softmax_confidence)`` arrays."""
    processed = [
        preprocess_for_phobert(t, use_word_segment=bundle["use_word_segment"])
        for t in texts
    ]
    preds: list[int] = []
    confs: list[float] = []
    device = bundle["device"]
    use_amp = device.startswith("cuda")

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
        temperature = float(bundle.get("temperature", 1.0))
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        batch_conf, batch_pred = torch.max(probs, dim=-1)
        preds.extend(batch_pred.cpu().tolist())
        confs.extend(batch_conf.cpu().tolist())

    return np.asarray(preds, dtype=int), np.asarray(confs, dtype=float)
