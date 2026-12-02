"""Streamlit demo app for 3-class Vietnamese social-media sentiment analysis.

Supports offline CPU execution, model caching via ``st.cache_resource``, automatic
fallback to TF-IDF baseline when PhoBERT checkpoint is absent, single-comment prediction,
batched CSV upload + export, and live model comparison charts from ``reports/``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.inference import (
    DEFAULT_MODEL_PATH,
    DEFAULT_PHOBERT_DIR,
    LABEL_NAMES_EN,
    LABEL_NAMES_VI,
    ModelKey,
    load_predictor,
    predict,
    predict_batch,
)

DEMO_CSV_PATH = Path("data/demo_sample.csv")
REPORTS_DIR = Path("reports")

EXAMPLE_COMMENTS: list[tuple[str, str]] = [
    ("Tích cực", "Giao hàng siêu nhanh, đóng gói cẩn thận, rất đáng tiền!"),
    ("Tiêu cực", "Ko đc như quảng cáo, dùng 2 hôm đã hỏng, quá thất vọng."),
    ("Trung tính", "Shop ơi cho mình hỏi mẫu này còn size M không vậy?"),
    ("Phủ định", "Video này không tệ đâu, xem khá cuốn."),
    ("Slang + Emoji", "Hàng đẹp vl, 10 điểm ko có nhưng 😍"),
]

st.set_page_config(
    page_title="Phân loại Cảm xúc Tiếng Việt",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="Đang tải mô hình vào bộ nhớ (chỉ tải 1 lần)...")
def get_cached_predictor(
    model_key: ModelKey,
    baseline_path: str,
    phobert_dir: str,
) -> dict[str, Any]:
    return load_predictor(
        model_key,
        baseline_path=Path(baseline_path),
        phobert_dir=Path(phobert_dir),
        device="cpu",
        allow_fallback=True,
    )


def _format_confidence(confidence: float | None, calibrated: bool) -> str:
    if confidence is None:
        return "Không có (mô hình không hỗ trợ xác suất dự đoán)"
    tag = "đã hiệu chuẩn trên train" if calibrated else "softmax chưa hiệu chuẩn"
    return f"{confidence:.3f} ({tag})"


def _render_single_result(result: dict[str, Any], latency_ms: float, calibrated: bool) -> None:
    label_id = int(result["label"])
    label_vi = LABEL_NAMES_VI[label_id]
    label_en = LABEL_NAMES_EN[label_id]
    msg = f"**Dự đoán: {label_vi} (`{label_id}` — {label_en})** | Mô hình: `{result['model_name']}`"

    if label_id == 2:
        st.success(msg)
    elif label_id == 0:
        st.error(msg)
    else:
        st.info(msg)

    col1, col2 = st.columns(2)
    col1.metric("Độ tin cậy (Confidence)", _format_confidence(result["confidence"], calibrated))
    col2.metric("Thời gian xử lý", f"{latency_ms:.1f} ms")


def _render_report_tab() -> None:
    st.subheader("Kết quả đánh giá In-Domain vs Out-of-Domain")
    st.caption(
        "Hai bảng dưới đây được tách riêng theo Evaluation Protocol v1.0 "
        "(không gộp số liệu giữa hai miền dữ liệu khác nhau)."
    )

    phobert_eval_path = REPORTS_DIR / "eval_phobert_v2_sqrt_balanced_seed123_test_social.json"
    phobert_eval: dict[str, Any] | None = None
    if phobert_eval_path.is_file():
        phobert_eval = json.loads(phobert_eval_path.read_text(encoding="utf-8"))

    def _build_table(csv_path: Path, split_key: str) -> pd.DataFrame | None:
        if not csv_path.is_file():
            return None
        df = pd.read_csv(csv_path)
        if phobert_eval and split_key in phobert_eval.get("splits", {}):
            s = phobert_eval["splits"][split_key]
            ci = s["macro_f1_ci"]
            phobert_row = pd.DataFrame(
                [
                    {
                        "Mô hình": phobert_eval["run_name"],
                        "Tập": split_key,
                        "n": s["n"],
                        "macro-F1 [95% CI]": f"{s['macro_f1']:.4f} [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]",
                        "F1 neg": round(s["f1_negative"], 4),
                        "F1 neu": round(s["f1_neutral"], 4),
                        "F1 pos": round(s["f1_positive"], 4),
                        "Acc": round(s["accuracy"], 4),
                    }
                ]
            )
            df = pd.concat([df, phobert_row], ignore_index=True)
        return df

    col_in, col_out = st.columns(2)
    with col_in:
        st.markdown("**1. In-Domain: UIT-VSFC test (n = 3,166)**")
        df_test = _build_table(REPORTS_DIR / "baseline_summary_test.csv", "test")
        if df_test is not None:
            st.dataframe(df_test, use_container_width=True, hide_index=True)
        else:
            st.info("Chưa có file `reports/baseline_summary_test.csv`.")

    with col_out:
        st.markdown("**2. Out-of-Domain: Social Holdout (n = 280 labeled)**")
        df_social = _build_table(REPORTS_DIR / "baseline_summary_social.csv", "social")
        if df_social is not None:
            st.dataframe(df_social, use_container_width=True, hide_index=True)
        else:
            st.info("Chưa có file `reports/baseline_summary_social.csv`.")

    fig_dir = REPORTS_DIR / "figures"
    cm_svm = fig_dir / "cm_svm_tfidf_word12_social.png"
    cm_phobert = fig_dir / "cm_phobert_v2_sqrt_balanced_seed123_social.png"
    if cm_svm.is_file() or cm_phobert.is_file():
        st.markdown("**3. Confusion Matrix trên Social Holdout (Domain Shift)**")
        c1, c2 = st.columns(2)
        if cm_svm.is_file():
            c1.image(str(cm_svm), caption="LinearSVC Baseline (macro-F1 = 0.3751)")
        if cm_phobert.is_file():
            c2.image(str(cm_phobert), caption="PhoBERT-base-v2 (macro-F1 = 0.8134)")

    st.markdown("---")
    st.markdown(
        "**Lưu ý giới hạn (Limitations):** Mô hình được huấn luyện trên UIT-VSFC (phản hồi sinh viên), "
        "nên dù PhoBERT chuyển giao tốt sang bình luận mạng xã hội (`0.8134` macro-F1), "
        "hệ thống vẫn có thể dự đoán nhầm các câu **mỉa mai (sarcasm)**, **chỉ có emoji**, "
        "**viết không dấu hoàn toàn**, hoặc **phụ thuộc ngữ cảnh bài đăng ngoài**. "
        "Ứng dụng chạy hoàn toàn offline và không lưu trữ bình luận người dùng."
    )


# ==================== HEADER & SIDEBAR ====================
st.title("📊 Phân loại Cảm xúc Bình luận Tiếng Việt")
st.caption("Dự án Trí tuệ Nhân tạo — Nhóm 15 | Phân loại 3 lớp: Tiêu cực (0) · Trung tính (1) · Tích cực (2)")

st.sidebar.header("⚙️ Cấu hình Mô hình")
model_options: dict[str, ModelKey] = {
    "Baseline (TF-IDF — nhanh, CPU < 2 ms)": "baseline",
    "PhoBERT-base-v2 (khuyên dùng MXH — CPU ~107 ms)": "phobert",
}
selected_label = st.sidebar.radio(
    "Chọn mô hình phân loại:",
    options=list(model_options.keys()),
    index=0,
)
selected_key: ModelKey = model_options[selected_label]

with st.sidebar.expander("Nâng cao: đường dẫn artifact"):
    baseline_path_input = st.text_input("Baseline artifact:", value=str(DEFAULT_MODEL_PATH))
    phobert_dir_input = st.text_input("PhoBERT checkpoint dir:", value=str(DEFAULT_PHOBERT_DIR))

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Tóm tắt hiệu năng (Out-of-Domain MXH):**\n"
    "- Baseline LinearSVC: `0.3751` macro-F1 (~1 ms/câu)\n"
    "- PhoBERT-base-v2: **`0.8134`** macro-F1 (~107 ms/câu)"
)

predictor_bundle: dict[str, Any] | None = None
load_error: str | None = None
try:
    predictor_bundle = get_cached_predictor(selected_key, baseline_path_input, phobert_dir_input)
except FileNotFoundError as err:
    load_error = str(err)
except Exception as err:
    load_error = f"Lỗi khi tải mô hình: {err}"

if load_error:
    st.error(load_error)
elif predictor_bundle and predictor_bundle.get("fallback_reason"):
    st.warning(predictor_bundle["fallback_reason"])

# ==================== MAIN TABS ====================
tab_single, tab_batch, tab_report = st.tabs(
    ["📝 Dự đoán câu đơn", "📂 Dự đoán hàng loạt (CSV)", "📈 So sánh Mô hình & Báo cáo"]
)

# --- TAB 1: SINGLE PREDICTION ---
with tab_single:
    st.subheader("Nhập bình luận cần phân tích")
    if "single_input_text" not in st.session_state:
        st.session_state["single_input_text"] = ""

    st.caption("Hoặc chọn nhanh một câu mẫu:")
    ex_cols = st.columns(len(EXAMPLE_COMMENTS))
    for col, (tag, sample_text) in zip(ex_cols, EXAMPLE_COMMENTS):
        if col.button(tag, use_container_width=True):
            st.session_state["single_input_text"] = sample_text

    user_input = st.text_area(
        "Nội dung bình luận:",
        key="single_input_text",
        height=110,
        placeholder="Ví dụ: Sản phẩm này dùng rất ổn, giao hàng nhanh!",
    )

    if st.button("Phân tích cảm xúc", type="primary"):
        if predictor_bundle is None:
            st.error("Chưa tải được mô hình. Hãy chạy `python -m src.train_baseline` trước.")
        elif not user_input.strip():
            st.warning("Vui lòng nhập nội dung bình luận trước khi phân tích.")
        else:
            t0 = time.perf_counter()
            result = predict(user_input, predictor_bundle)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _render_single_result(
                result,
                elapsed_ms,
                calibrated=bool(predictor_bundle.get("calibrated", False)),
            )

# --- TAB 2: BATCH CSV PREDICTION ---
with tab_batch:
    st.subheader("Phân tích hàng loạt từ file CSV")
    st.markdown("File CSV cần có cột **`text_raw`** (dữ liệu chỉ xử lý trên bộ nhớ tạm, không lưu trữ).")

    col_up, col_demo = st.columns([3, 1])
    uploaded_file = col_up.file_uploader("Tải lên file CSV:", type=["csv"])
    use_demo_csv = col_demo.checkbox(
        "Dùng file mẫu (demo_sample.csv)",
        value=False,
        disabled=not DEMO_CSV_PATH.is_file(),
    )

    df_input: pd.DataFrame | None = None
    if uploaded_file is not None:
        try:
            df_input = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Không đọc được file CSV: {exc}")
    elif use_demo_csv and DEMO_CSV_PATH.is_file():
        df_input = pd.read_csv(DEMO_CSV_PATH)

    if df_input is not None:
        if "text_raw" not in df_input.columns:
            st.error("File CSV thiếu cột bắt buộc `text_raw`.")
        else:
            raw_series = df_input["text_raw"].fillna("").astype(str)
            valid_mask = raw_series.str.strip().ne("")
            n_total = len(df_input)
            n_valid = int(valid_mask.sum())
            n_skipped = n_total - n_valid

            st.write(f"Đã tải **{n_total}** dòng ({n_valid} dòng hợp lệ, {n_skipped} dòng trống sẽ được bỏ qua).")
            st.dataframe(df_input.head(5), use_container_width=True, hide_index=True)

            if (
                predictor_bundle is not None
                and predictor_bundle.get("backend") == "phobert"
                and n_valid > 200
            ):
                est_sec = n_valid * 0.11
                st.warning(
                    f"Bạn đang chọn PhoBERT trên CPU với {n_valid} bình luận "
                    f"(ước tính ~{est_sec:.0f} giây). Có thể chuyển sang Baseline nếu cần chạy tức thì."
                )

            if st.button("Chạy phân tích toàn bộ file", type="primary"):
                if predictor_bundle is None:
                    st.error("Chưa tải được mô hình.")
                elif n_valid == 0:
                    st.warning("Không có dòng bình luận hợp lệ nào trong file.")
                else:
                    df_valid = df_input[valid_mask].copy().reset_index(drop=True)
                    texts = df_valid["text_raw"].astype(str).tolist()
                    chunk_size = 32
                    all_results: list[dict[str, Any]] = []

                    progress = st.progress(0.0, text="Đang phân tích bình luận...")
                    t0 = time.perf_counter()
                    for start in range(0, len(texts), chunk_size):
                        chunk = texts[start : start + chunk_size]
                        all_results.extend(predict_batch(chunk, predictor_bundle, batch_size=chunk_size))
                        done = min(len(texts), start + len(chunk))
                        progress.progress(
                            done / len(texts),
                            text=f"Đã xử lý {done}/{len(texts)} bình luận...",
                        )
                    total_sec = time.perf_counter() - t0
                    progress.empty()

                    df_valid["label_id"] = [r["label"] for r in all_results]
                    df_valid["label_name"] = [LABEL_NAMES_VI[r["label"]] for r in all_results]
                    df_valid["confidence"] = [
                        round(r["confidence"], 4) if r["confidence"] is not None else None
                        for r in all_results
                    ]
                    df_valid["model_name"] = [r["model_name"] for r in all_results]

                    st.session_state["batch_result_df"] = df_valid
                    st.session_state["batch_elapsed_sec"] = total_sec

    if "batch_result_df" in st.session_state:
        res_df: pd.DataFrame = st.session_state["batch_result_df"]
        elapsed_sec: float = st.session_state.get("batch_elapsed_sec", 0.0)
        counts = res_df["label_id"].value_counts().to_dict()

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Tổng bình luận", len(res_df))
        k2.metric("Tích cực (2)", counts.get(2, 0))
        k3.metric("Trung tính (1)", counts.get(1, 0))
        k4.metric("Tiêu cực (0)", counts.get(0, 0))
        k5.metric("Thời gian", f"{elapsed_sec:.2f} s")

        chart_df = pd.DataFrame(
            {
                "Nhãn": ["Tiêu cực (0)", "Trung tính (1)", "Tích cực (2)"],
                "Số lượng": [counts.get(0, 0), counts.get(1, 0), counts.get(2, 0)],
            }
        ).set_index("Nhãn")
        st.bar_chart(chart_df)

        filter_labels = st.multiselect(
            "Lọc theo nhãn hiển thị:",
            options=["Tiêu cực", "Trung tính", "Tích cực"],
            default=["Tiêu cực", "Trung tính", "Tích cực"],
        )
        filtered = res_df[res_df["label_name"].isin(filter_labels)]
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        csv_bytes = res_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Tải xuống kết quả (CSV)",
            data=csv_bytes,
            file_name="sentiment_predictions.csv",
            mime="text/csv",
        )

# --- TAB 3: MODEL COMPARISON & REPORT ---
with tab_report:
    _render_report_tab()
