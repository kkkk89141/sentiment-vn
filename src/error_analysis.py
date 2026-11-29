"""Run E0 Dummy + TF-IDF baselines, export standard prediction CSVs, and analyze errors.

Reuses Member A's ``src.train_baseline.build_models`` without modifying it so Member B
can generate reproducible ``reports/preds_<model>_<split>.csv`` files for fair
comparison (Bootstrap 95% CI, paired bootstrap, confusion matrices, error taxonomy)
against PhoBERT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.evaluate import (
    LABEL_MAP,
    analyze_errors_by_flags,
    compute_metrics,
    export_markdown_report_tables,
    measure_latency,
    plot_and_save_confusion_matrix,
)
from src.train_baseline import build_models


def _predict_with_confidence(
    model: Pipeline | DummyClassifier, texts: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Return integer predictions and max-class confidence (NaN if unsupported)."""
    y_pred = np.asarray(model.predict(texts), dtype=int)
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(texts), dtype=float)
        conf = np.max(probs, axis=1)
    else:
        conf = np.full(len(y_pred), np.nan, dtype=float)
    return y_pred, conf


def _load_eval_frame(split_name: str, data_dir: Path, social_path: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load split DataFrame normalized to columns: id, text_raw, y_true, source, flags."""
    if split_name in {"val", "validation"}:
        df = pd.read_csv(data_dir / "validation.csv")
        df["y_true"] = df["label"].astype(int)
        df["flags"] = ""
        return df, None

    if split_name == "test":
        df = pd.read_csv(data_dir / "test.csv")
        df["y_true"] = df["label"].astype(int)
        df["flags"] = ""
        return df, None

    if split_name == "social":
        df_all = pd.read_csv(social_path)
        df_labeled = (
            df_all[df_all["annotation_status"] == "labeled"]
            .copy()
            .reset_index(drop=True)
        )
        df_labeled["y_true"] = df_labeled["adjudicated_label"].astype(int)
        df_ambig = (
            df_all[df_all["annotation_status"] == "ambiguous"]
            .copy()
            .reset_index(drop=True)
        )
        return df_labeled, df_ambig

    raise ValueError(f"Split không hỗ trợ: {split_name}. Chọn trong: val, test, social.")


def _export_predictions(
    df_split: pd.DataFrame,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    model_name: str,
    save_path: Path,
) -> pd.DataFrame:
    out_df = pd.DataFrame(
        {
            "id": df_split["id"].astype(str),
            "y_true": df_split["y_true"].astype(int),
            "y_pred": y_pred.astype(int),
            "confidence": np.round(confidence, 4),
            "model_name": model_name,
            "source": df_split["source"] if "source" in df_split.columns else "unknown",
            "flags": df_split["flags"] if "flags" in df_split.columns else "",
            "text_raw": df_split["text_raw"].astype(str),
        }
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(save_path, index=False)
    return out_df


def evaluate_hard_cases(
    models: dict[str, Any],
    hard_cases_path: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """Qualitative check on synthetic hard cases (never counted in headline metrics)."""
    df_hc = pd.read_csv(hard_cases_path)
    df_valid = df_hc[df_hc["expected_label"].notna()].copy().reset_index(drop=True)
    texts = df_valid["text"].astype(str).tolist()
    y_true = df_valid["expected_label"].astype(int).to_numpy()

    summary_rows: list[dict[str, Any]] = []
    detailed = df_valid[["case_id", "category", "text", "expected_label", "flags"]].copy()

    for name, model in models.items():
        y_pred, _ = _predict_with_confidence(model, texts)
        detailed[f"pred_{name}"] = y_pred
        acc = float(np.mean(y_pred == y_true))
        summary_rows.append(
            {
                "model_name": name,
                "n_labeled_hard_cases": len(y_true),
                "correct": int(np.sum(y_pred == y_true)),
                "accuracy": round(acc, 4),
            }
        )

    detailed.to_csv(output_dir / "hard_cases_baseline_predictions.csv", index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "hard_cases_baseline_summary.csv", index=False)
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện 1 lần E0 Dummy + 3 baselines và xuất file preds + phân tích lỗi chuẩn protocol."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/vietnamese_students_feedback"),
    )
    parser.add_argument(
        "--social-path",
        type=Path,
        default=Path("data/social_test_pilot.csv"),
    )
    parser.add_argument(
        "--hard-cases",
        type=Path,
        default=Path("data/hard_cases.csv"),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val"],
        choices=["val", "test", "social"],
        help="Các split cần xuất dự đoán (mặc định chỉ 'val' để giữ nguyên tắc không chạm test sớm).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--eval-hard-cases", action="store_true")
    parser.add_argument("--benchmark-latency", action="store_true")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(args.data_dir / "train.csv")
    train_texts = train_df["text_raw"].astype(str).tolist()
    train_labels = train_df["label"].astype(int).tolist()

    models: dict[str, Any] = {
        "e0_dummy_majority": DummyClassifier(strategy="most_frequent"),
        **build_models(),
    }

    print(f"Đang fit {len(models)} mốc đối chiếu trên UIT-VSFC train ({len(train_texts)} mẫu)...")
    for name, model in models.items():
        model.fit(train_texts, train_labels)

    for split in args.splits:
        print(f"\n================ SPLIT: {split} ================")
        df_split, df_ambig = _load_eval_frame(split, args.data_dir, args.social_path)
        texts = df_split["text_raw"].astype(str).tolist()
        y_true = df_split["y_true"].astype(int).to_numpy()

        split_summary: list[dict[str, Any]] = []
        split_metrics_full: dict[str, Any] = {}

        for name, model in models.items():
            y_pred, conf = _predict_with_confidence(model, texts)
            pred_path = args.output_dir / f"preds_{name}_{split}.csv"
            pred_df = _export_predictions(df_split, y_pred, conf, name, pred_path)

            metrics = compute_metrics(
                y_true, y_pred, compute_ci=True, n_boot=args.n_boot, seed=args.seed
            )
            ci = metrics["macro_f1_ci"]
            split_metrics_full[name] = metrics
            split_summary.append(
                {
                    "Mô hình": name,
                    "Tập": split,
                    "n": metrics["n"],
                    "macro-F1 [95% CI]": f"{metrics['macro_f1']:.4f} [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]",
                    "F1 neg": round(metrics["f1_negative"], 4),
                    "F1 neu": round(metrics["f1_neutral"], 4),
                    "F1 pos": round(metrics["f1_positive"], 4),
                    "Acc": round(metrics["accuracy"], 4),
                }
            )
            print(
                f"  {name:20s} | macro-F1={metrics['macro_f1']:.4f} "
                f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] | "
                f"F1-neu={metrics['f1_neutral']:.4f} | acc={metrics['accuracy']:.4f}"
            )

            fig_path = args.output_dir / "figures" / f"cm_{name}_{split}.png"
            plot_and_save_confusion_matrix(
                y_true, y_pred, model_name=f"{name} ({split})", save_path=fig_path
            )

            if split == "social":
                analysis = analyze_errors_by_flags(
                    pred_df,
                    y_pred,
                    y_prob=conf,
                    model_name=f"{name}_{split}",
                    output_dir=args.output_dir,
                )
                md = export_markdown_report_tables(analysis, model_name=f"{name} ({split})")
                (args.output_dir / f"error_report_{name}_{split}.md").write_text(
                    md, encoding="utf-8"
                )

                if df_ambig is not None and not df_ambig.empty:
                    ambig_texts = df_ambig["text_raw"].astype(str).tolist()
                    ambig_preds, ambig_conf = _predict_with_confidence(model, ambig_texts)
                    ambig_out = df_ambig[["id", "source", "text_raw", "annotator_1", "annotator_2", "flags"]].copy()
                    ambig_out["y_pred"] = ambig_preds
                    ambig_out["pred_name"] = [LABEL_MAP[int(x)] for x in ambig_preds]
                    ambig_out["confidence"] = np.round(ambig_conf, 4)
                    ambig_out.to_csv(
                        args.output_dir / f"ambiguous_{name}_{split}.csv", index=False
                    )

        summary_df = pd.DataFrame(split_summary)
        summary_df.to_csv(args.output_dir / f"baseline_summary_{split}.csv", index=False)
        (args.output_dir / f"baseline_metrics_{split}.json").write_text(
            json.dumps(split_metrics_full, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nĐã lưu bảng tổng hợp -> {args.output_dir / f'baseline_summary_{split}.csv'}")

    if args.eval_hard_cases and args.hard_cases.is_file():
        print("\n================ HARD CASES (Định tính) ================")
        hc_df = evaluate_hard_cases(models, args.hard_cases, args.output_dir)
        print(hc_df.to_string(index=False))

    if args.benchmark_latency:
        print("\n================ LATENCY BENCHMARK (CPU) ================")
        sample_texts = pd.read_csv(args.data_dir / "validation.csv")["text_raw"].astype(str).head(100).tolist()
        latency_report: dict[str, Any] = {}
        for name, model in models.items():
            if name == "e0_dummy_majority":
                continue
            lat = measure_latency(lambda t, m=model: int(m.predict([t])[0]), sample_texts, warmup=10)
            latency_report[name] = lat
            print(f"  {name:20s} | p50={lat['p50_ms']:.3f} ms | p95={lat['p95_ms']:.3f} ms")
        (args.output_dir / "latency_baselines.json").write_text(
            json.dumps(latency_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
