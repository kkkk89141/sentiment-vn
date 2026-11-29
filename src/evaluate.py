"""Evaluation metrics, bootstrap CI, paired testing, and error analysis.

Implements Evaluation Protocol v1.0 (``doc/evaluation_protocol.md``).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

LABEL_IDS: list[int] = [0, 1, 2]
LABEL_MAP: dict[int, str] = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_NAMES: list[str] = ["negative", "neutral", "positive"]


def macro_f1_present_classes(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute macro-F1 averaged over classes present in ``y_true``."""
    present = sorted({int(label) for label in y_true})
    if not present:
        return 0.0
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=present,
            average="macro",
            zero_division=0,
        )
    )


def bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Compute percentile bootstrap confidence interval for macro-F1."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    n = len(y_true_arr)
    point = macro_f1_present_classes(y_true_arr, y_pred_arr)
    if n == 0:
        return {
            "point": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "n_boot": n_boot,
            "seed": seed,
        }

    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[i] = macro_f1_present_classes(y_true_arr[idx], y_pred_arr[idx])

    ci_low = float(np.percentile(scores, 100 * (alpha / 2)))
    ci_high = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return {
        "point": point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_boot": n_boot,
        "seed": seed,
    }


def paired_bootstrap_diff(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired bootstrap test for ``macro_f1(B) - macro_f1(A)`` on the same samples."""
    y_true_arr = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(y_pred_a, dtype=int)
    pred_b = np.asarray(y_pred_b, dtype=int)
    if not (len(y_true_arr) == len(pred_a) == len(pred_b)):
        raise ValueError("y_true, y_pred_a, và y_pred_b phải có cùng độ dài.")

    n = len(y_true_arr)
    score_a = macro_f1_present_classes(y_true_arr, pred_a)
    score_b = macro_f1_present_classes(y_true_arr, pred_b)
    diff_point = score_b - score_a

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1_a = macro_f1_present_classes(y_true_arr[idx], pred_a[idx])
        f1_b = macro_f1_present_classes(y_true_arr[idx], pred_b[idx])
        diffs[i] = f1_b - f1_a

    ci_low = float(np.percentile(diffs, 100 * (alpha / 2)))
    ci_high = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    # Two-sided bootstrap p-value approximation around 0
    p_pos = float(np.mean(diffs <= 0.0))
    p_neg = float(np.mean(diffs >= 0.0))
    p_value = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    significant = bool(ci_low > 0.0 or ci_high < 0.0)

    return {
        "n": n,
        "macro_f1_a": score_a,
        "macro_f1_b": score_b,
        "diff_b_minus_a": float(diff_point),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "significant_95": significant,
        "n_boot": n_boot,
        "seed": seed,
    }


def _collect_sample_warnings(y_true: np.ndarray, prefix: str = "") -> list[str]:
    """Emit protocol warnings when sample size < 30 or class support < 20."""
    warnings_list: list[str] = []
    tag = f"[{prefix}] " if prefix else ""
    n = len(y_true)
    if n < 30:
        warnings_list.append(f"{tag}Tổng số mẫu nhỏ (n={n} < 30); kết quả có độ bất định cao.")
    for label_id, label_name in LABEL_MAP.items():
        support = int(np.sum(y_true == label_id))
        if 0 < support < 20:
            warnings_list.append(
                f"{tag}Lớp '{label_name}' có ít mẫu (support={support} < 20); CI rất rộng."
            )
    return warnings_list


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    compute_ci: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Tính toán toàn diện các chỉ số đánh giá chính (ưu tiên Macro-F1 + 95% CI)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    macro_f1 = macro_f1_present_classes(y_true_arr, y_pred_arr)
    weighted_f1 = float(
        f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
    )
    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    report: dict[str, Any] = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=LABEL_IDS,
        target_names=LABEL_NAMES,
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=LABEL_IDS).tolist()
    per_class_support = {
        name: int(report[name]["support"]) for name in LABEL_NAMES
    }

    result: dict[str, Any] = {
        "n": int(len(y_true_arr)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "f1_negative": float(report["negative"]["f1-score"]),
        "f1_neutral": float(report["neutral"]["f1-score"]),
        "f1_positive": float(report["positive"]["f1-score"]),
        "per_class_support": per_class_support,
        "confusion_matrix": cm,
        "warnings": _collect_sample_warnings(y_true_arr),
        "detailed_report": report,
    }
    if compute_ci:
        result["macro_f1_ci"] = bootstrap_macro_f1_ci(
            y_true_arr, y_pred_arr, n_boot=n_boot, seed=seed
        )
    return result


def evaluate_by_group(
    df: pd.DataFrame,
    group_col: str,
    *,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute metrics per group (e.g., platform ``source``) with sample-size warnings."""
    if group_col not in df.columns:
        raise ValueError(f"Không tìm thấy cột nhóm '{group_col}' trong dữ liệu dự đoán.")

    grouped_results: dict[str, dict[str, Any]] = {}
    for group_val, sub in df.groupby(df[group_col].fillna("unknown")):
        y_t = sub[y_true_col].astype(int).to_numpy()
        y_p = sub[y_pred_col].astype(int).to_numpy()
        metrics = compute_metrics(y_t, y_p, compute_ci=True, n_boot=n_boot, seed=seed)
        metrics["warnings"] = _collect_sample_warnings(y_t, prefix=f"{group_col}={group_val}")
        grouped_results[str(group_val)] = metrics
    return grouped_results


def measure_latency(
    predict_fn: Callable[[str], Any],
    texts: list[str],
    warmup: int = 10,
) -> dict[str, float | int]:
    """Measure single-comment inference latency (p50/p95/mean in ms) after warmup."""
    if not texts:
        raise ValueError("Danh sách texts không được rỗng khi đo latency.")

    for sample in texts[: min(warmup, len(texts))]:
        predict_fn(sample)

    latencies_ms: list[float] = []
    for text in texts:
        t0 = time.perf_counter()
        predict_fn(text)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "n_samples": len(texts),
        "warmup": min(warmup, len(texts)),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def plot_and_save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: str | Path = "reports/figures/confusion_matrix.png",
) -> None:
    """Vẽ và lưu Confusion Matrix dạng số lượng và phần trăm theo hàng."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    cm_percent = (
        np.divide(
            cm.astype("float"),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )
        * 100
    )

    annot = np.empty_like(cm, dtype=object)
    nrows, ncols = cm.shape
    for i in range(nrows):
        for j in range(ncols):
            annot[i, j] = f"{cm[i, j]}\n({cm_percent[i, j]:.1f}%)"

    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        cbar=False,
    )
    plt.xlabel("Nhãn dự đoán (Predicted)", fontweight="bold")
    plt.ylabel("Nhãn thực tế (Ground Truth)", fontweight="bold")
    plt.title(f"Confusion Matrix — {model_name}", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def analyze_errors_by_flags(
    df_eval: pd.DataFrame,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    model_name: str = "Baseline",
    output_dir: str | Path = "reports",
) -> dict[str, pd.DataFrame]:
    """Phân tích lỗi chi tiết theo nhóm cờ (flags), theo nền tảng (source), và xuất mẫu sai."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = df_eval.copy().reset_index(drop=True)
    true_col = "y_true" if "y_true" in df.columns else "adjudicated_label"
    if true_col not in df.columns:
        raise ValueError("DataFrame đánh giá phải có cột 'y_true' hoặc 'adjudicated_label'.")

    df["y_true"] = df[true_col].astype(int)
    df["y_pred"] = np.asarray(y_pred, dtype=int)
    df["true_name"] = df["y_true"].map(LABEL_MAP)
    df["pred_name"] = df["y_pred"].map(LABEL_MAP)
    df["is_correct"] = df["y_true"] == df["y_pred"]
    if y_prob is not None:
        df["confidence"] = np.round(np.asarray(y_prob, dtype=float), 4)
    elif "confidence" not in df.columns:
        df["confidence"] = np.nan

    if "flags" not in df.columns:
        df["flags"] = ""
    if "source" not in df.columns:
        df["source"] = "unknown"

    # 1. BẢNG PHÂN TÍCH LỖI THEO NHÓM CỜ NGÔN NGỮ (FLAGS)
    df["flags_clean"] = df["flags"].fillna("normal_clean").replace("", "normal_clean")
    df_exploded = df.assign(flag_item=df["flags_clean"].str.split("|")).explode("flag_item")

    flag_records: list[dict[str, Any]] = []
    for flag_name, group in df_exploded.groupby("flag_item"):
        total = len(group)
        errors = int((~group["is_correct"]).sum())
        error_rate = (errors / total) * 100
        acc = (1.0 - errors / total) * 100
        macro_f1 = (
            macro_f1_present_classes(
                group["y_true"].to_numpy(), group["y_pred"].to_numpy()
            )
            * 100
        )

        wrong_group = group[~group["is_correct"]]
        if len(wrong_group) > 0:
            confusion_pairs = (
                wrong_group["true_name"] + " → " + wrong_group["pred_name"]
            ).value_counts()
            top_confusion = f"{confusion_pairs.index[0]} ({confusion_pairs.iloc[0]})"
        else:
            top_confusion = "Không có lỗi"

        flag_records.append(
            {
                "Nhóm hiện tượng (Flag)": flag_name,
                "Số mẫu": total,
                "Số mẫu sai": errors,
                "Tỷ lệ lỗi (%)": round(error_rate, 2),
                "Accuracy (%)": round(acc, 2),
                "Macro-F1 (%)": round(macro_f1, 2),
                "Cảnh báo cỡ mẫu": "n<30" if total < 30 else "",
                "Kiểu nhầm phổ biến nhất (Thực tế → Dự đoán)": top_confusion,
            }
        )

    df_flag_summary = (
        pd.DataFrame(flag_records)
        .sort_values(by=["Tỷ lệ lỗi (%)", "Số mẫu"], ascending=[False, False])
        .reset_index(drop=True)
    )

    # 2. BẢNG ĐÁNH GIÁ THEO NỀN TẢNG MẠNG XÃ HỘI (SOURCE)
    source_records: list[dict[str, Any]] = []
    for src_name, group in df.groupby("source"):
        total = len(group)
        errors = int((~group["is_correct"]).sum())
        macro_f1 = (
            macro_f1_present_classes(
                group["y_true"].to_numpy(), group["y_pred"].to_numpy()
            )
            * 100
        )
        acc = float(accuracy_score(group["y_true"], group["y_pred"]) * 100)

        source_records.append(
            {
                "Nền tảng (Source)": src_name,
                "Số mẫu": total,
                "Số mẫu sai": errors,
                "Accuracy (%)": round(acc, 2),
                "Macro-F1 (%)": round(macro_f1, 2),
                "Cảnh báo cỡ mẫu": "n<30" if total < 30 else "",
            }
        )

    df_source_summary = (
        pd.DataFrame(source_records)
        .sort_values(by="Macro-F1 (%)", ascending=True)
        .reset_index(drop=True)
    )

    # 3. DANH SÁCH CHI TIẾT CÁC MẪU ĐOÁN SAI (ERROR CASES)
    error_cols = [
        col
        for col in ["id", "source", "text_raw", "true_name", "pred_name", "confidence", "flags"]
        if col in df.columns
    ]
    df_errors = df[~df["is_correct"]][error_cols].copy()

    safe_name = model_name.lower().replace(" ", "_")
    df_flag_summary.to_csv(out_dir / f"error_by_flags_{safe_name}.csv", index=False)
    df_source_summary.to_csv(out_dir / f"eval_by_source_{safe_name}.csv", index=False)
    df_errors.to_csv(out_dir / f"error_analysis_{safe_name}.csv", index=False)

    return {
        "flag_summary": df_flag_summary,
        "source_summary": df_source_summary,
        "error_samples": df_errors,
    }


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as Markdown table with a fallback if ``tabulate`` is absent."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        headers = [str(col) for col in df.columns]
        sep = ["---"] * len(headers)
        rows = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for _, row in df.iterrows():
            vals = [str(row[c]).replace("|", "\\|") for c in df.columns]
            rows.append("| " + " | ".join(vals) + " |")
        return "\n".join(rows)


def export_markdown_report_tables(
    analysis_results: dict[str, pd.DataFrame],
    model_name: str = "Baseline",
    max_error_examples: int = 10,
) -> str:
    """Chuyển đổi kết quả Error Analysis thành định dạng bảng Markdown cho báo cáo."""
    flag_df = analysis_results["flag_summary"]
    source_df = analysis_results["source_summary"]
    err_df = analysis_results["error_samples"].head(max_error_examples)

    md_lines = [
        f"#### Phân tích lỗi chi tiết — Mô hình: {model_name}\n",
        "**1. Bảng thống kê lỗi theo hiện tượng ngôn ngữ (Flags):**\n",
        _df_to_markdown(flag_df),
        "\n\n**2. Hiệu năng theo nền tảng mạng xã hội (Source):**\n",
        _df_to_markdown(source_df),
        f"\n\n**3. Một số ví dụ dự đoán sai điển hình (Top {len(err_df)} mẫu):**\n",
        _df_to_markdown(err_df),
    ]
    return "\n".join(md_lines)


def _load_prediction_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file dự đoán: {path}")
    df = pd.read_csv(path)
    required = {"id", "y_true", "y_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} thiếu cột bắt buộc: {sorted(missing)}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đánh giá file dự đoán theo Evaluation Protocol v1.0."
    )
    parser.add_argument("--pred", type=Path, required=True, help="File CSV dự đoán chính.")
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="File CSV dự đoán của mô hình đối chiếu (để chạy paired_bootstrap_diff: pred - compare).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Đường dẫn xuất JSON metrics.")
    parser.add_argument("--group-col", type=str, default=None, help="Cột nhóm (vd: source).")
    parser.add_argument("--fig", type=Path, default=None, help="Đường dẫn lưu Confusion Matrix PNG.")
    parser.add_argument("--model-name", type=str, default=None, help="Tên hiển thị của mô hình.")
    parser.add_argument(
        "--error-analysis",
        action="store_true",
        help="Chạy phân tích lỗi theo flags/source và xuất bảng Markdown.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = _load_prediction_csv(args.pred)
    model_name = args.model_name
    if not model_name:
        if "model_name" in df.columns and df["model_name"].notna().any():
            model_name = str(df["model_name"].dropna().iloc[0])
        else:
            model_name = args.pred.stem

    y_true = df["y_true"].astype(int).to_numpy()
    y_pred = df["y_pred"].astype(int).to_numpy()

    metrics = compute_metrics(
        y_true, y_pred, compute_ci=True, n_boot=args.n_boot, seed=args.seed
    )
    output_payload: dict[str, Any] = {
        "model_name": model_name,
        "pred_file": str(args.pred),
        "overall": metrics,
    }

    ci = metrics["macro_f1_ci"]
    print(
        f"[{model_name}] n={metrics['n']} | "
        f"macro-F1={metrics['macro_f1']:.4f} "
        f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] | "
        f"F1(neg/neu/pos)={metrics['f1_negative']:.4f}/"
        f"{metrics['f1_neutral']:.4f}/{metrics['f1_positive']:.4f} | "
        f"acc={metrics['accuracy']:.4f}"
    )
    for warn in metrics["warnings"]:
        print(f"  [WARNING] {warn}")

    if args.group_col:
        by_group = evaluate_by_group(
            df, args.group_col, n_boot=args.n_boot, seed=args.seed
        )
        output_payload[f"by_{args.group_col}"] = by_group
        print(f"\n--- Kết quả theo {args.group_col} ---")
        for g_name, g_metrics in by_group.items():
            g_ci = g_metrics["macro_f1_ci"]
            print(
                f"  {g_name}: n={g_metrics['n']}, "
                f"macro-F1={g_metrics['macro_f1']:.4f} "
                f"[{g_ci['ci_low']:.4f}, {g_ci['ci_high']:.4f}]"
            )
            for warn in g_metrics["warnings"]:
                print(f"    [WARNING] {warn}")

    if args.compare:
        df_base = _load_prediction_csv(args.compare)
        merged = pd.merge(
            df_base[["id", "y_true", "y_pred"]],
            df[["id", "y_true", "y_pred"]],
            on="id",
            suffixes=("_a", "_b"),
            validate="one_to_one",
        )
        if not np.array_equal(merged["y_true_a"].to_numpy(), merged["y_true_b"].to_numpy()):
            raise ValueError("Nhãn y_true giữa hai file dự đoán không khớp nhau.")
        paired = paired_bootstrap_diff(
            merged["y_true_a"].to_numpy(),
            merged["y_pred_a"].to_numpy(),
            merged["y_pred_b"].to_numpy(),
            n_boot=args.n_boot,
            seed=args.seed,
        )
        output_payload["paired_comparison"] = {
            "baseline_file": str(args.compare),
            "candidate_file": str(args.pred),
            **paired,
        }
        sig_text = "CÓ ý nghĩa thống kê (95% CI không chứa 0)" if paired["significant_95"] else "KHÔNG đủ bằng chứng (95% CI chứa 0)"
        print(
            f"\n--- Paired Bootstrap ({model_name} - {args.compare.stem}) ---\n"
            f"  diff={paired['diff_b_minus_a']:+.4f} "
            f"[{paired['ci_low']:+.4f}, {paired['ci_high']:+.4f}], "
            f"p={paired['p_value']:.4f} -> {sig_text}"
        )

    if args.fig:
        plot_and_save_confusion_matrix(y_true, y_pred, model_name=model_name, save_path=args.fig)
        print(f"Đã lưu confusion matrix -> {args.fig}")

    if args.error_analysis:
        y_prob = df["confidence"].to_numpy() if "confidence" in df.columns else None
        analysis = analyze_errors_by_flags(
            df, y_pred, y_prob=y_prob, model_name=model_name, output_dir=args.output_dir
        )
        md_text = export_markdown_report_tables(analysis, model_name=model_name)
        md_path = args.output_dir / f"error_report_{model_name.lower().replace(' ', '_')}.md"
        md_path.write_text(md_text, encoding="utf-8")
        print(f"Đã lưu báo cáo lỗi Markdown -> {md_path}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(output_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Đã lưu metrics JSON -> {args.out}")


if __name__ == "__main__":
    main()
