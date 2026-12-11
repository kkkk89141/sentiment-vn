"""Train, ablate (E4), and compare TF-IDF sentiment baselines on UIT-VSFC.

Default mode preserves the W07 3-model baseline (NB, LR, LinearSVC on word (1,2)).
Pass ``--ablation`` to run E4 preprocessing/feature ablations (word vs char_wb (3,5)
vs word+char FeatureUnion, emoji retention, versioned teencode normalization, and
GridSearch over ``C`` strictly on validation) with optional train-only probability
calibration (``--calibrate``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import build_tfidf_vectorizer

LABEL_IDS = [0, 1, 2]
LABEL_NAMES = ["negative", "neutral", "positive"]


def load_split(path: Path, text_column: str = "text_raw") -> tuple[list[str], list[int]]:
    """Load and validate one labeled CSV split."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {path}")

    frame = pd.read_csv(path)
    missing_columns = {text_column, "label"} - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{path} thiếu cột bắt buộc: {sorted(missing_columns)}")
    if frame.empty:
        raise ValueError(f"Split không có dữ liệu: {path}")
    if frame[text_column].isna().any():
        raise ValueError(f"Cột {text_column} có giá trị rỗng trong {path}")

    labels = pd.to_numeric(frame["label"], errors="raise").astype(int)
    invalid_labels = sorted(set(labels) - set(LABEL_IDS))
    if invalid_labels:
        raise ValueError(f"Nhãn không hợp lệ trong {path}: {invalid_labels}")

    texts = frame[text_column].astype(str).tolist()
    if any(not text.strip() for text in texts):
        raise ValueError(f"Cột {text_column} có câu rỗng trong {path}")
    return texts, labels.tolist()


def build_models() -> dict[str, Pipeline]:
    """Return the three W07 classifiers with a shared TF-IDF word (1,2) setup."""
    classifiers = {
        "nb_tfidf_word12": MultinomialNB(),
        "lr_tfidf_word12": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "svm_tfidf_word12": CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced", random_state=42),
            cv=5,
            method="sigmoid",
        ),
    }
    return {
        name: Pipeline(
            [
                ("tfidf", build_tfidf_vectorizer()),
                ("classifier", classifier),
            ]
        )
        for name, classifier in classifiers.items()
    }


def _make_svm(c_value: float, calibrate: bool) -> LinearSVC | CalibratedClassifierCV:
    base = LinearSVC(C=c_value, class_weight="balanced", random_state=42)
    if not calibrate:
        return base
    # Fits 5-fold calibration strictly inside the training split (zero val/test leakage)
    return CalibratedClassifierCV(estimator=base, cv=5, method="sigmoid")


def build_ablation_candidates(
    *,
    c_values: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0),
    calibrate: bool = False,
) -> list[dict[str, Any]]:
    """Build controlled E4 ablation & GridSearch candidates (one factor at a time)."""
    feature_specs: list[tuple[str, dict[str, Any]]] = [
        ("word12_v1", {"mode": "word12", "use_teencode": False, "collapse_elongated": False, "keep_emoji": False}),
        ("word12_emoji", {"mode": "word12_emoji", "use_teencode": False, "collapse_elongated": False}),
        ("word12_teencode", {"mode": "word12_emoji", "use_teencode": True, "collapse_elongated": True}),
        ("char35", {"mode": "char35", "use_teencode": False, "collapse_elongated": False}),
        ("word_char", {"mode": "word_char", "use_teencode": False, "collapse_elongated": False}),
        ("word_char_teencode", {"mode": "word_char", "use_teencode": True, "collapse_elongated": True}),
    ]

    candidates: list[dict[str, Any]] = []
    # 1) Controlled single-factor ablation with fixed C=1.0
    for feat_name, feat_kwargs in feature_specs:
        candidates.append(
            {
                "name": f"svm_{feat_name}_c1.0",
                "family": "LinearSVC" + ("+Calibrated" if calibrate else ""),
                "feature_set": feat_name,
                "C": 1.0,
                "calibrated": calibrate,
                "pipeline": Pipeline(
                    [
                        ("tfidf", build_tfidf_vectorizer(**feat_kwargs)),
                        ("classifier", _make_svm(1.0, calibrate=calibrate)),
                    ]
                ),
            }
        )

    # 2) Controlled C GridSearch on the strongest combined representation (word_char + teencode)
    best_feat_kwargs = {"mode": "word_char", "use_teencode": True, "collapse_elongated": True}
    for c_val in c_values:
        if c_val != 1.0:
            candidates.append(
                {
                    "name": f"svm_word_char_teencode_c{c_val}",
                    "family": "LinearSVC" + ("+Calibrated" if calibrate else ""),
                    "feature_set": "word_char_teencode",
                    "C": c_val,
                    "calibrated": calibrate,
                    "pipeline": Pipeline(
                        [
                            ("tfidf", build_tfidf_vectorizer(**best_feat_kwargs)),
                            ("classifier", _make_svm(c_val, calibrate=calibrate)),
                        ]
                    ),
                }
            )
        candidates.append(
            {
                "name": f"lr_word_char_teencode_c{c_val}",
                "family": "LogisticRegression",
                "feature_set": "word_char_teencode",
                "C": c_val,
                "calibrated": True,
                "pipeline": Pipeline(
                    [
                        ("tfidf", build_tfidf_vectorizer(**best_feat_kwargs)),
                        (
                            "classifier",
                            LogisticRegression(
                                C=c_val,
                                max_iter=1000,
                                class_weight="balanced",
                                random_state=42,
                            ),
                        ),
                    ]
                ),
            }
        )
    return candidates


def evaluate_model(
    model: Pipeline, texts: list[str], labels: list[int]
) -> dict[str, Any]:
    predictions = model.predict(texts)
    report = classification_report(
        labels,
        predictions,
        labels=LABEL_IDS,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "accuracy": float(accuracy_score(labels, predictions)),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in LABEL_NAMES
        },
    }


def _export_protocol_preds(
    model: Pipeline,
    model_name: str,
    df_split: pd.DataFrame,
    y_true_col: str,
    save_path: Path,
    text_column: str = "text_raw",
) -> None:
    texts = df_split[text_column].astype(str).tolist()
    y_pred = np.asarray(model.predict(texts), dtype=int)
    if hasattr(model, "predict_proba"):
        conf = np.max(np.asarray(model.predict_proba(texts), dtype=float), axis=1)
    else:
        conf = np.full(len(y_pred), np.nan, dtype=float)

    out_df = pd.DataFrame(
        {
            "id": df_split["id"].astype(str),
            "y_true": df_split[y_true_col].astype(int),
            "y_pred": y_pred,
            "confidence": np.round(conf, 4),
            "model_name": model_name,
            "source": df_split["source"] if "source" in df_split.columns else "unknown",
            "flags": df_split["flags"] if "flags" in df_split.columns else "",
            "text_raw": texts,
        }
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(save_path, index=False)


def train_baselines(
    train_path: Path,
    validation_path: Path,
    output_path: Path,
    metrics_path: Path,
    text_column: str = "text_raw",
) -> dict[str, Any]:
    """Fit W07 baselines on train, choose by validation macro-F1, and save the winner."""
    train_texts, train_labels = load_split(train_path, text_column)
    validation_texts, validation_labels = load_split(validation_path, text_column)

    results: dict[str, Any] = {}
    best_name = ""
    best_score = -1.0
    best_model: Pipeline | None = None

    for name, model in build_models().items():
        model.fit(train_texts, train_labels)
        metrics = evaluate_model(model, validation_texts, validation_labels)
        results[name] = metrics
        print(f"{name}: validation macro-F1={metrics['macro_f1']:.4f}")
        if metrics["macro_f1"] > best_score:
            best_name = name
            best_score = metrics["macro_f1"]
            best_model = model

    if best_model is None:
        raise RuntimeError("Không huấn luyện được baseline nào.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": best_model, "model_name": best_name, "calibrated": hasattr(best_model, "predict_proba")},
        output_path,
    )
    metrics_path.write_text(
        json.dumps(
            {
                "selection_metric": "validation_macro_f1",
                "selected_model": best_name,
                "validation_rows": len(validation_labels),
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Đã lưu mô hình tốt nhất: {best_name} -> {output_path}")
    print(f"Đã lưu metric validation -> {metrics_path}")
    return results


def run_ablation(
    train_path: Path,
    validation_path: Path,
    output_path: Path,
    reports_dir: Path,
    *,
    calibrate: bool = True,
    text_column: str = "text_raw",
    eval_splits: list[str] | None = None,
    test_path: Path = Path("data/vietnamese_students_feedback/test.csv"),
    social_path: Path = Path("data/social_test_pilot.csv"),
) -> dict[str, Any]:
    """Run E4 preprocessing + feature ablation and GridSearch strictly on validation."""
    train_texts, train_labels = load_split(train_path, text_column)
    validation_texts, validation_labels = load_split(validation_path, text_column)

    candidates = build_ablation_candidates(calibrate=calibrate)
    rows: list[dict[str, Any]] = []
    full_results: dict[str, Any] = {}
    best_name = ""
    best_score = -1.0
    best_model: Pipeline | None = None
    best_calibrated = False

    print(f"Chạy E4 Ablation & GridSearch ({len(candidates)} cấu hình) trên train -> validation...")
    for item in candidates:
        name = item["name"]
        pipeline: Pipeline = item["pipeline"]
        pipeline.fit(train_texts, train_labels)
        metrics = evaluate_model(pipeline, validation_texts, validation_labels)
        full_results[name] = {
            "family": item["family"],
            "feature_set": item["feature_set"],
            "C": item["C"],
            "calibrated": item["calibrated"],
            **metrics,
        }
        rows.append(
            {
                "model_name": name,
                "family": item["family"],
                "feature_set": item["feature_set"],
                "C": item["C"],
                "macro_f1": round(metrics["macro_f1"], 4),
                "f1_negative": round(metrics["per_class"]["negative"]["f1"], 4),
                "f1_neutral": round(metrics["per_class"]["neutral"]["f1"], 4),
                "f1_positive": round(metrics["per_class"]["positive"]["f1"], 4),
                "accuracy": round(metrics["accuracy"], 4),
            }
        )
        print(
            f"  {name:34s} | val macro-F1={metrics['macro_f1']:.4f} | "
            f"F1-neu={metrics['per_class']['neutral']['f1']:.4f} | acc={metrics['accuracy']:.4f}"
        )
        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            best_name = name
            best_model = pipeline
            best_calibrated = bool(item["calibrated"])

    if best_model is None:
        raise RuntimeError("Không huấn luyện được mô hình ablation nào.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "pipeline": best_model,
            "model_name": best_name,
            "calibrated": best_calibrated,
        },
        output_path,
    )
    summary_df = pd.DataFrame(rows).sort_values(by="macro_f1", ascending=False).reset_index(drop=True)
    summary_df.to_csv(reports_dir / "baseline_ablation_val.csv", index=False)
    (reports_dir / "baseline_ablation_val.json").write_text(
        json.dumps(
            {
                "selection_metric": "validation_macro_f1",
                "selected_model": best_name,
                "selected_macro_f1": best_score,
                "validation_rows": len(validation_labels),
                "results": full_results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Export protocol-standard predictions for winning baseline on requested splits
    splits = eval_splits or ["val"]
    if "val" in splits:
        val_df = pd.read_csv(validation_path)
        _export_protocol_preds(
            best_model, best_name, val_df, "label", reports_dir / f"preds_{best_name}_val.csv", text_column
        )
    if "test" in splits and test_path.is_file():
        test_df = pd.read_csv(test_path)
        _export_protocol_preds(
            best_model, best_name, test_df, "label", reports_dir / f"preds_{best_name}_test.csv", text_column
        )
    if "social" in splits and social_path.is_file():
        social_all = pd.read_csv(social_path)
        social_labeled = social_all[social_all["annotation_status"] == "labeled"].copy().reset_index(drop=True)
        _export_protocol_preds(
            best_model,
            best_name,
            social_labeled,
            "adjudicated_label",
            reports_dir / f"preds_{best_name}_social.csv",
            text_column,
        )

    print(f"\nMô hình E4 tốt nhất trên validation: {best_name} (macro-F1={best_score:.4f})")
    print(f"Đã lưu artifact -> {output_path}")
    print(f"Đã lưu bảng ablation -> {reports_dir / 'baseline_ablation_val.csv'}")
    return full_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/vietnamese_students_feedback/train.csv"),
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=Path("data/vietnamese_students_feedback/validation.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/baseline.joblib"),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("reports/baseline_validation.json"),
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--text-column", default="text_raw")
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Chạy thí nghiệm E4 (word/char n-gram, emoji, teencode, GridSearch C trên validation).",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Bọc LinearSVC bằng CalibratedClassifierCV (cv=5, fit train-only) để xuất confidence.",
    )
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        default=["val"],
        choices=["val", "test", "social"],
        help="Các split xuất file preds_*.csv khi chạy --ablation (mặc định chỉ 'val').",
    )
    args = parser.parse_args()

    if args.ablation:
        run_ablation(
            args.train,
            args.validation,
            args.output,
            args.reports_dir,
            calibrate=args.calibrate,
            text_column=args.text_column,
            eval_splits=args.eval_splits,
        )
        return

    train_baselines(
        args.train,
        args.validation,
        args.output,
        args.metrics,
        args.text_column,
    )


if __name__ == "__main__":
    main()
