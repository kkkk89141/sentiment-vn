"""Fine-tune PhoBERT (vinai/phobert-base-v2) for 3-class Vietnamese sentiment analysis.

Designed to run cleanly on Google Colab (T4/L4), Kaggle (T4/P100), or local GPU/CPU.
Supports:
- ``--smoke-test`` for quick tokenization + 1-batch forward/backward verification
- Word segmentation toggle (``--use-word-segment`` / ``--no-word-segment``) for ablation
- Train-only class weighting (``standard`` | ``balanced`` | ``sqrt_balanced``) for neutral F1
- Model selection strictly by ``validation macro-F1`` (never test)
- Standard ``reports/preds_<run_name>_<split>.csv`` and JSON experiment log export
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.evaluate import (
    LABEL_IDS,
    LABEL_MAP,
    analyze_errors_by_flags,
    compute_metrics,
    export_markdown_report_tables,
    macro_f1_present_classes,
    measure_latency,
    plot_and_save_confusion_matrix,
)
from src.phobert_inference import (
    META_FILENAME,
    fit_temperature_scaling,
    load_phobert,
    predict_batch,
    predict_phobert,
    preprocess_for_phobert,
)


@dataclass
class TrainConfig:
    run_name: str = "phobert_v2_seg_ce_seed42"
    model_name_or_path: str = "vinai/phobert-base-v2"
    max_length: int = 128
    batch_size: int = 16
    grad_accum_steps: int = 1
    learning_rate: float = 2e-5
    epochs: int = 5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    use_word_segment: bool = True
    class_weight: str = "standard"  # standard | balanced | sqrt_balanced
    early_stopping_patience: int = 2
    seed: int = 42


class SentimentDataset(Dataset):
    """Pre-tokenized dataset for fast epoch iteration."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: Any,
        max_length: int,
        use_word_segment: bool,
    ) -> None:
        processed = [
            preprocess_for_phobert(t, use_word_segment=use_word_segment) for t in texts
        ]
        self.encodings = tokenizer(
            processed,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def compute_train_class_weights(
    train_labels: list[int], mode: str, device: str
) -> torch.Tensor | None:
    """Compute class weights strictly on train labels to avoid leakage."""
    if mode == "standard":
        return None
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(LABEL_IDS),
        y=np.array(train_labels),
    )
    if mode == "balanced":
        weights = raw_weights
    elif mode == "sqrt_balanced":
        weights = np.sqrt(raw_weights)
        weights = weights / np.mean(weights)
    else:
        raise ValueError(
            f"class_weight không hợp lệ: {mode}. Chọn: standard, balanced, sqrt_balanced."
        )
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    criterion: nn.Module,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on a DataLoader and return ``(loss, y_true, y_pred, confidence)``."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    conf_all: list[float] = []
    use_amp = device.startswith("cuda")

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_items += bs

        probs = torch.softmax(logits.float(), dim=-1)
        conf, preds = torch.max(probs, dim=-1)
        y_true_all.extend(labels.cpu().tolist())
        y_pred_all.extend(preds.cpu().tolist())
        conf_all.extend(conf.cpu().tolist())

    avg_loss = total_loss / max(1, total_items)
    return (
        avg_loss,
        np.asarray(y_true_all, dtype=int),
        np.asarray(y_pred_all, dtype=int),
        np.asarray(conf_all, dtype=float),
    )


def run_smoke_test(
    cfg: TrainConfig, hard_cases_path: Path, device: str
) -> None:
    """Verify Vietnamese word segmentation, PhoBERT tokenization, and 1-batch forward/backward."""
    print(f"=== SMOKE TEST PhoBERT ({cfg.model_name_or_path}) on {device} ===")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name_or_path, num_labels=len(LABEL_IDS)
    ).to(device)

    if hard_cases_path.is_file():
        hc = pd.read_csv(hard_cases_path)
        samples = hc["text"].astype(str).head(8).tolist()
    else:
        samples = [
            "Video này không tệ đâu",
            "Đẹp vl 😍",
            "Ko đc như quảng cáo, thất vọng",
            "Phim hay nhưng kết thúc dở quá",
            "Giá bao nhiêu vậy ad?",
            "Hay quá ha, chờ 2 tiếng mới có đồ ăn",
            "Đỉnh của chóp 👏",
            "Tội nghiệp bé quá, mong bé mau khỏe",
        ]

    print("\n1) Kiểm tra tách từ + tokenization:")
    segmented = [
        preprocess_for_phobert(s, use_word_segment=cfg.use_word_segment)
        for s in samples
    ]
    for raw, seg in zip(samples, segmented):
        toks = tokenizer.tokenize(seg)
        print(f"  RAW: {raw}")
        print(f"  SEG: {seg}")
        print(f"  TOK ({len(toks)}): {toks[:16]}")

    print("\n2) Kiểm tra 1 batch forward + backward:")
    batch = tokenizer(
        segmented,
        padding=True,
        truncation=True,
        max_length=cfg.max_length,
        return_tensors="pt",
    )
    batch = {k: v.to(device) for k, v in batch.items()}
    dummy_labels = torch.tensor([i % 3 for i in range(len(samples))], device=device)
    model.train()
    outputs = model(**batch, labels=dummy_labels)
    loss = outputs.loss
    loss.backward()
    print(
        f"  Logits shape: {tuple(outputs.logits.shape)} | "
        f"Loss: {loss.item():.4f} | Backward OK!"
    )


def _export_split_predictions(
    bundle: dict[str, Any],
    df_split: pd.DataFrame,
    split_name: str,
    run_name: str,
    reports_dir: Path,
    batch_size: int = 32,
) -> dict[str, Any]:
    texts = df_split["text_raw"].astype(str).tolist()
    y_true = df_split["y_true"].astype(int).to_numpy()
    y_pred, conf = predict_batch(texts, bundle, batch_size=batch_size)

    pred_df = pd.DataFrame(
        {
            "id": df_split["id"].astype(str),
            "y_true": y_true,
            "y_pred": y_pred,
            "confidence": np.round(conf, 4),
            "model_name": run_name,
            "source": df_split["source"] if "source" in df_split.columns else "unknown",
            "flags": df_split["flags"] if "flags" in df_split.columns else "",
            "text_raw": texts,
        }
    )
    pred_path = reports_dir / f"preds_{run_name}_{split_name}.csv"
    pred_df.to_csv(pred_path, index=False)

    metrics = compute_metrics(y_true, y_pred, compute_ci=True, n_boot=1000, seed=42)
    ci = metrics["macro_f1_ci"]
    print(
        f"[{run_name} | {split_name}] n={metrics['n']} | "
        f"macro-F1={metrics['macro_f1']:.4f} [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] | "
        f"F1(neg/neu/pos)={metrics['f1_negative']:.4f}/{metrics['f1_neutral']:.4f}/{metrics['f1_positive']:.4f}"
    )

    fig_path = reports_dir / "figures" / f"cm_{run_name}_{split_name}.png"
    plot_and_save_confusion_matrix(
        y_true, y_pred, model_name=f"{run_name} ({split_name})", save_path=fig_path
    )

    if split_name == "social":
        analysis = analyze_errors_by_flags(
            pred_df,
            y_pred,
            y_prob=conf,
            model_name=f"{run_name}_{split_name}",
            output_dir=reports_dir,
        )
        md = export_markdown_report_tables(
            analysis, model_name=f"{run_name} ({split_name})"
        )
        (reports_dir / f"error_report_{run_name}_{split_name}.md").write_text(
            md, encoding="utf-8"
        )

    return metrics


def train_and_evaluate(
    cfg: TrainConfig,
    data_dir: Path,
    social_path: Path,
    checkpoint_dir: Path,
    reports_dir: Path,
    eval_splits: list[str],
    benchmark_cpu_latency: bool,
) -> None:
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== TRAIN PhoBERT: {cfg.run_name} ===")
    print(f"Device: {device} ({gpu_name}) | Config: {json.dumps(asdict(cfg))}")

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "validation.csv")
    train_texts = train_df["text_raw"].astype(str).tolist()
    train_labels = train_df["label"].astype(int).tolist()
    val_texts = val_df["text_raw"].astype(str).tolist()
    val_labels = val_df["label"].astype(int).tolist()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    train_ds = SentimentDataset(
        train_texts, train_labels, tokenizer, cfg.max_length, cfg.use_word_segment
    )
    val_ds = SentimentDataset(
        val_texts, val_labels, tokenizer, cfg.max_length, cfg.use_word_segment
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=0
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name_or_path, num_labels=len(LABEL_IDS)
    ).to(device)

    class_weights = compute_train_class_weights(train_labels, cfg.class_weight, device)
    if class_weights is not None:
        print(f"Class weights ({cfg.class_weight}, train-only): {class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    val_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    steps_per_epoch = max(1, (len(train_loader) + cfg.grad_accum_steps - 1) // cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, Any]] = []
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_train = 0

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels) / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            bs = labels.size(0)
            running_loss += float(loss.item()) * cfg.grad_accum_steps * bs
            n_train += bs

            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = running_loss / max(1, n_train)
        val_loss, y_true_val, y_pred_val, _ = evaluate_loader(
            model, val_loader, device, val_criterion
        )
        val_macro_f1 = macro_f1_present_classes(y_true_val, y_pred_val)
        val_metrics_quick = compute_metrics(y_true_val, y_pred_val, compute_ci=False)

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "val_f1_negative": round(val_metrics_quick["f1_negative"], 4),
            "val_f1_neutral": round(val_metrics_quick["f1_neutral"], 4),
            "val_f1_positive": round(val_metrics_quick["f1_positive"], 4),
            "val_accuracy": round(val_metrics_quick["accuracy"], 4),
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{cfg.epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_macro_f1={val_macro_f1:.4f} | "
            f"F1-neu={val_metrics_quick['f1_neutral']:.4f}"
        )

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            patience_counter = 0
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            meta = {
                **asdict(cfg),
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "gpu_name": gpu_name,
                "git_commit": get_git_commit(),
            }
            (checkpoint_dir / META_FILENAME).write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"  -> Đã lưu best checkpoint tại {checkpoint_dir} (val macro-F1={best_val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg.early_stopping_patience:
                print(f"Early stopping sau epoch {epoch} (patience={cfg.early_stopping_patience}).")
                break

    train_seconds = time.perf_counter() - t_start

    # Reload best checkpoint for clean evaluation & standardized prediction CSV export
    best_bundle = load_phobert(checkpoint_dir, device=device)
    split_reports: dict[str, Any] = {}

    for split in eval_splits:
        if split == "val":
            df_s = val_df.copy()
            df_s["y_true"] = df_s["label"].astype(int)
            df_s["flags"] = ""
            split_reports["val"] = _export_split_predictions(
                best_bundle, df_s, "val", cfg.run_name, reports_dir
            )
        elif split == "test":
            df_s = pd.read_csv(data_dir / "test.csv")
            df_s["y_true"] = df_s["label"].astype(int)
            df_s["flags"] = ""
            split_reports["test"] = _export_split_predictions(
                best_bundle, df_s, "test", cfg.run_name, reports_dir
            )
        elif split == "social":
            df_all = pd.read_csv(social_path)
            df_labeled = (
                df_all[df_all["annotation_status"] == "labeled"]
                .copy()
                .reset_index(drop=True)
            )
            df_labeled["y_true"] = df_labeled["adjudicated_label"].astype(int)
            split_reports["social"] = _export_split_predictions(
                best_bundle, df_labeled, "social", cfg.run_name, reports_dir
            )
            df_ambig = (
                df_all[df_all["annotation_status"] == "ambiguous"]
                .copy()
                .reset_index(drop=True)
            )
            if not df_ambig.empty:
                ambig_preds, ambig_conf = predict_batch(
                    df_ambig["text_raw"].astype(str).tolist(), best_bundle
                )
                ambig_out = df_ambig[
                    ["id", "source", "text_raw", "annotator_1", "annotator_2", "flags"]
                ].copy()
                ambig_out["y_pred"] = ambig_preds
                ambig_out["pred_name"] = [LABEL_MAP[int(x)] for x in ambig_preds]
                ambig_out["confidence"] = np.round(ambig_conf, 4)
                ambig_out.to_csv(
                    reports_dir / f"ambiguous_{cfg.run_name}_social.csv", index=False
                )

    latency_cpu: dict[str, Any] | None = None
    if benchmark_cpu_latency:
        print("\nĐang đo latency CPU trên 50 câu (sau warm-up 5 câu)...")
        cpu_bundle = load_phobert(checkpoint_dir, device="cpu")
        sample_texts = val_texts[:50]
        latency_cpu = measure_latency(
            lambda t: predict_phobert(t, cpu_bundle), sample_texts, warmup=5
        )
        print(
            f"  CPU latency | p50={latency_cpu['p50_ms']:.1f} ms | "
            f"p95={latency_cpu['p95_ms']:.1f} ms"
        )

    run_log = {
        "config": asdict(cfg),
        "gpu_name": gpu_name,
        "git_commit": get_git_commit(),
        "train_seconds": round(train_seconds, 2),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "history": history,
        "splits": split_reports,
        "latency_cpu": latency_cpu,
    }
    log_path = reports_dir / f"metrics_{cfg.run_name}.json"
    log_path.write_text(json.dumps(run_log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu toàn bộ log thực nghiệm -> {log_path}")


def evaluate_saved_checkpoint(
    cfg: TrainConfig,
    data_dir: Path,
    social_path: Path,
    checkpoint_dir: Path,
    reports_dir: Path,
    eval_splits: list[str],
    benchmark_cpu_latency: bool,
    calibrate_temperature: bool = False,
) -> None:
    """Evaluate an already-trained PhoBERT checkpoint on requested splits without retraining."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = load_phobert(checkpoint_dir, device=device)
    run_name = bundle["model_name"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    split_reports: dict[str, Any] = {}

    if calibrate_temperature:
        val_df = pd.read_csv(data_dir / "validation.csv")
        temperature = fit_temperature_scaling(
            val_df["text_raw"].astype(str).tolist(),
            val_df["label"].astype(int).tolist(),
            bundle,
        )
        print(f"Đã hiệu chuẩn PhoBERT bằng temperature scaling: T={temperature:.4f}")

    for split in eval_splits:
        if split == "val":
            df_s = pd.read_csv(data_dir / "validation.csv")
            df_s["y_true"] = df_s["label"].astype(int)
            df_s["flags"] = ""
            split_reports["val"] = _export_split_predictions(
                bundle, df_s, "val", run_name, reports_dir
            )
        elif split == "test":
            df_s = pd.read_csv(data_dir / "test.csv")
            df_s["y_true"] = df_s["label"].astype(int)
            df_s["flags"] = ""
            split_reports["test"] = _export_split_predictions(
                bundle, df_s, "test", run_name, reports_dir
            )
        elif split == "social":
            df_all = pd.read_csv(social_path)
            df_labeled = (
                df_all[df_all["annotation_status"] == "labeled"]
                .copy()
                .reset_index(drop=True)
            )
            df_labeled["y_true"] = df_labeled["adjudicated_label"].astype(int)
            split_reports["social"] = _export_split_predictions(
                bundle, df_labeled, "social", run_name, reports_dir
            )
            df_ambig = (
                df_all[df_all["annotation_status"] == "ambiguous"]
                .copy()
                .reset_index(drop=True)
            )
            if not df_ambig.empty:
                ambig_preds, ambig_conf = predict_batch(
                    df_ambig["text_raw"].astype(str).tolist(), bundle
                )
                ambig_out = df_ambig[
                    ["id", "source", "text_raw", "annotator_1", "annotator_2", "flags"]
                ].copy()
                ambig_out["y_pred"] = ambig_preds
                ambig_out["pred_name"] = [LABEL_MAP[int(x)] for x in ambig_preds]
                ambig_out["confidence"] = np.round(ambig_conf, 4)
                ambig_out.to_csv(
                    reports_dir / f"ambiguous_{run_name}_social.csv", index=False
                )

    latency_cpu: dict[str, Any] | None = None
    if benchmark_cpu_latency:
        print("\nĐang đo latency CPU trên 50 câu (sau warm-up 5 câu)...")
        cpu_bundle = load_phobert(checkpoint_dir, device="cpu")
        sample_texts = (
            pd.read_csv(data_dir / "validation.csv")["text_raw"].astype(str).head(50).tolist()
        )
        latency_cpu = measure_latency(
            lambda t: predict_phobert(t, cpu_bundle), sample_texts, warmup=5
        )
        print(
            f"  CPU latency | p50={latency_cpu['p50_ms']:.1f} ms | "
            f"p95={latency_cpu['p95_ms']:.1f} ms"
        )

    out_path = reports_dir / f"eval_{run_name}_{'_'.join(eval_splits)}.json"
    out_path.write_text(
        json.dumps(
            {
                "run_name": run_name,
                "checkpoint_dir": str(checkpoint_dir),
                "splits": split_reports,
                "latency_cpu": latency_cpu,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Đã lưu kết quả đánh giá -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phobert_v1.json"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--class-weight",
        choices=["standard", "balanced", "sqrt_balanced"],
        default=None,
    )
    seg_group = parser.add_mutually_exclusive_group()
    seg_group.add_argument("--use-word-segment", dest="use_word_segment", action="store_true")
    seg_group.add_argument("--no-word-segment", dest="use_word_segment", action="store_false")
    parser.set_defaults(use_word_segment=None)

    parser.add_argument("--data-dir", type=Path, default=Path("data/vietnamese_students_feedback"))
    parser.add_argument("--social-path", type=Path, default=Path("data/social_test_pilot.csv"))
    parser.add_argument("--hard-cases", type=Path, default=Path("data/hard_cases.csv"))
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        default=["val"],
        choices=["val", "test", "social"],
        help="Mặc định chỉ đánh giá 'val'; chỉ thêm 'test social' ở lần chốt cuối.",
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Chỉ tải checkpoint có sẵn và đánh giá trên --eval-splits (không train lại).",
    )
    parser.add_argument(
        "--calibrate-temperature",
        action="store_true",
        help="Hiệu chuẩn softmax PhoBERT bằng temperature scaling trên UIT-VSFC validation.",
    )
    parser.add_argument("--benchmark-cpu-latency", action="store_true")
    args = parser.parse_args()

    cfg_dict: dict[str, Any] = {}
    if args.config and args.config.is_file():
        cfg_dict = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = TrainConfig(**cfg_dict)

    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.model_name is not None:
        cfg.model_name_or_path = args.model_name
    if args.max_length is not None:
        cfg.max_length = args.max_length
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        cfg.grad_accum_steps = args.grad_accum_steps
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.seed is not None:
        cfg.seed = args.seed
    if args.class_weight is not None:
        cfg.class_weight = args.class_weight
    if args.use_word_segment is not None:
        cfg.use_word_segment = args.use_word_segment

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.smoke_test:
        run_smoke_test(cfg, args.hard_cases, device)
        return

    ckpt_dir = args.checkpoint_dir or Path("artifacts") / cfg.run_name
    if args.eval_only:
        evaluate_saved_checkpoint(
            cfg=cfg,
            data_dir=args.data_dir,
            social_path=args.social_path,
            checkpoint_dir=ckpt_dir,
            reports_dir=args.reports_dir,
            eval_splits=args.eval_splits,
            benchmark_cpu_latency=args.benchmark_cpu_latency,
            calibrate_temperature=args.calibrate_temperature,
        )
        return

    train_and_evaluate(
        cfg=cfg,
        data_dir=args.data_dir,
        social_path=args.social_path,
        checkpoint_dir=ckpt_dir,
        reports_dir=args.reports_dir,
        eval_splits=args.eval_splits,
        benchmark_cpu_latency=args.benchmark_cpu_latency,
    )


if __name__ == "__main__":
    main()
