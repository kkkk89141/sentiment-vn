"""Train and compare simple TF-IDF sentiment baselines on UIT-VSFC."""

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import build_tfidf_vectorizer

LABEL_IDS = [0, 1, 2]
LABEL_NAMES = ["negative", "neutral", "positive"]


def load_split(path: Path, text_column: str) -> tuple[list[str], list[int]]:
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


def build_models() -> dict[str, Any]:
    """Return the three W07 classifiers with a shared TF-IDF setup."""
    classifiers = {
        "nb_tfidf_word12": MultinomialNB(),
        "lr_tfidf_word12": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "svm_tfidf_word12": LinearSVC(
            class_weight="balanced",
            random_state=42,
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


def train_baselines(
    train_path: Path,
    validation_path: Path,
    output_path: Path,
    metrics_path: Path,
    text_column: str = "text_raw",
) -> dict[str, Any]:
    """Fit on train, choose by validation macro-F1, and save the winner."""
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
        {"pipeline": best_model, "model_name": best_name},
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
    parser.add_argument("--text-column", default="text_raw")
    args = parser.parse_args()

    train_baselines(
        args.train,
        args.validation,
        args.output,
        args.metrics,
        args.text_column,
    )


if __name__ == "__main__":
    main()