"""Streamlit demo app for 3-class Vietnamese social-media sentiment analysis.

Designed with a warm, approachable UX for non-technical users while keeping full
scientific transparency (in-domain vs out-of-domain tables, Altair confusion matrices
rendered directly from JSON, calibration diagnostics, and latency) in the technical tab.
"""

from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from src.inference import (
    DEFAULT_MODEL_PATH,
    DEFAULT_PHOBERT_DIR,
    ModelKey,
    load_predictor,
    predict_batch,
    predict_detailed,
)

DEMO_CSV_PATH = Path("data/demo_sample.csv")
REPORTS_DIR = Path("reports")

LABEL_STYLE: dict[int, dict[str, str]] = {
    0: {"emoji": "😞", "name": "Tiêu cực", "en": "negative", "color": "#E5484D", "bg": "#FDECEC"},
    1: {"emoji": "😐", "name": "Trung tính", "en": "neutral", "color": "#6B7280", "bg": "#F1F3F5"},
    2: {"emoji": "😊", "name": "Tích cực", "en": "positive", "color": "#2F9E44", "bg": "#EBFBEE"},
}

EXAMPLE_CHIPS: list[tuple[str, str]] = [
    ("😍 Khen", "Shop giao nhanh ghê, đóng gói xinh xỉu luôn 🥰"),
    ("😡 Chê", "Ko đc như quảng cáo, dùng 2 hôm đã lỗi, quá thất vọng."),
    ("❓ Hỏi", "Shop ơi cho mình hỏi mẫu này còn size M không vậy?"),
    ("🙃 Mỉa mai", "Ừ giỏi lắm, chờ 2 tiếng mới có đồ ăn, tuyệt vời ghê 🙃"),
    ("🔤 Teencode", "Hàng đẹp vl, 10 điểm ko có nhưng 😍"),
    ("⚖️ Phủ định", "Video này không tệ đâu, xem khá cuốn."),
]

_HAS_ALNUM_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]")

st.set_page_config(
    page_title="Đoán cảm xúc bình luận Tiếng Việt",
    page_icon="💬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .result-card {
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin: 0.75rem 0 1rem 0;
        box-shadow: 0 4px 14px rgba(45, 42, 50, 0.06);
        border: 1px solid rgba(45, 42, 50, 0.08);
    }
    .result-header {
        display: flex;
        align-items: center;
        gap: 0.9rem;
    }
    .result-emoji {
        font-size: 2.6rem;
        line-height: 1;
    }
    .result-headline {
        font-size: 1.3rem;
        font-weight: 600;
        margin: 0;
    }
    .result-quote {
        margin-top: 0.55rem;
        font-size: 0.94rem;
        color: #4B4652;
        font-style: italic;
    }
    </style>
    """,
    unsafe_allow_html=True,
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


@st.cache_data(show_spinner=False)
def load_report_metrics(reports_dir: str = str(REPORTS_DIR)) -> dict[str, Any]:
    """Dynamically load metrics, confusion matrices, calibration, and latency from ``reports/``."""
    base = Path(reports_dir)
    data: dict[str, Any] = {}

    json_files = {
        "phobert_eval": base / "eval_phobert_v2_sqrt_balanced_seed123_test_social.json",
        "compare_test": base / "final_compare_in_domain_test.json",
        "compare_social": base / "final_compare_out_of_domain_social.json",
        "latency_baselines": base / "latency_baselines.json",
        "cm_svm_social": base / "cm_svm_tfidf_word12_social.json",
        "cm_phobert_social": base / "cm_phobert_v2_sqrt_balanced_seed123_social.json",
        "calibration": base / "calibration_phobert.json",
    }
    for key, path in json_files.items():
        if path.is_file():
            data[key] = json.loads(path.read_text(encoding="utf-8"))

    csv_files = {
        "baseline_test": base / "baseline_summary_test.csv",
        "baseline_social": base / "baseline_summary_social.csv",
        "baseline_ablation": base / "baseline_ablation_val.csv",
    }
    for key, path in csv_files.items():
        if path.is_file():
            data[key] = pd.read_csv(path)

    return data


def _is_emoji_only(text: str) -> bool:
    return not bool(_HAS_ALNUM_RE.search(text))


def _confidence_label(confidence: float) -> str:
    if confidence >= 0.85:
        return "Khá chắc chắn"
    if confidence >= 0.60:
        return "Tương đối"
    return "Chưa chắc lắm"


def _confidence_note(bundle: dict[str, Any]) -> str:
    backend = bundle.get("backend", "baseline")
    calibrated = bool(bundle.get("calibrated", False))
    if backend == "phobert":
        if calibrated:
            temp = bundle.get("temperature")
            t_str = f" (T={temp:.2f})" if isinstance(temp, (int, float)) else ""
            return f"Điểm tin cậy đã hiệu chuẩn bằng temperature scaling{t_str} trên validation — chỉ mang tính tham khảo."
        return "Điểm tin cậy là softmax chưa hiệu chuẩn, chỉ mang tính tham khảo."
    if calibrated:
        return "Điểm tin cậy là xác suất đã hiệu chuẩn (Platt scaling trên train), chỉ mang tính tham khảo."
    return "Mô hình này không hỗ trợ xác suất dự đoán."


def _detect_default_text_column(df: pd.DataFrame) -> str:
    if "text_raw" in df.columns:
        return "text_raw"
    text_candidates = [
        col for col in df.columns if df[col].dtype == object or pd.api.types.is_string_dtype(df[col])
    ]
    if not text_candidates:
        return str(df.columns[0])
    return max(
        text_candidates,
        key=lambda c: float(df[c].dropna().astype(str).str.len().mean() or 0.0),
    )


def _render_cm_altair(cm_matrix: list[list[int]], title: str) -> alt.Chart:
    labels = ["Tiêu cực", "Trung tính", "Tích cực"]
    records: list[dict[str, Any]] = []
    for i, true_name in enumerate(labels):
        row_total = sum(cm_matrix[i]) or 1
        for j, pred_name in enumerate(labels):
            count = int(cm_matrix[i][j])
            pct = (count / row_total) * 100.0
            records.append(
                {
                    "Thực tế": true_name,
                    "Dự đoán": pred_name,
                    "Số lượng": count,
                    "Tỷ lệ (%)": round(pct, 1),
                    "Hiển thị": f"{count}\n({pct:.1f}%)",
                }
            )
    df_cm = pd.DataFrame(records)
    base = alt.Chart(df_cm).encode(
        x=alt.X("Dự đoán:N", sort=labels, title="Nhãn dự đoán"),
        y=alt.Y("Thực tế:N", sort=labels, title="Nhãn thực tế"),
    )
    heatmap = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("Tỷ lệ (%):Q", scale=alt.Scale(scheme="orangered"), legend=None),
        tooltip=["Thực tế", "Dự đoán", "Số lượng", "Tỷ lệ (%)"],
    )
    text = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text="Hiển thị:N",
        color=alt.condition(alt.datum["Tỷ lệ (%)"] > 50, alt.value("white"), alt.value("#2D2A32")),
    )
    return (heatmap + text).properties(title=title, height=260)


def render_sidebar(reports: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    st.sidebar.header("🎛️ Chọn chế độ")

    phobert_eval = reports.get("phobert_eval", {})
    phobert_social_f1 = phobert_eval.get("splits", {}).get("social", {}).get("macro_f1")
    phobert_p50 = phobert_eval.get("latency_cpu", {}).get("p50_ms")

    compare_social = reports.get("compare_social", {})
    svm_social_f1 = compare_social.get("paired_comparison", {}).get("macro_f1_a")
    svm_p50 = reports.get("latency_baselines", {}).get("svm_tfidf_word12", {}).get("p50_ms")

    phobert_help_parts = ["PhoBERT-base-v2 fine-tuned trên UIT-VSFC."]
    if isinstance(phobert_social_f1, (int, float)):
        phobert_help_parts.append(f"Social macro-F1: {phobert_social_f1:.4f}.")
    if isinstance(phobert_p50, (int, float)):
        phobert_help_parts.append(f"Độ trễ CPU p50: ~{phobert_p50:.0f} ms/câu.")

    base_help_parts = ["TF-IDF + LinearSVC (nhanh cho file lớn)."]
    if isinstance(svm_social_f1, (int, float)):
        base_help_parts.append(f"Social macro-F1 (W07): {svm_social_f1:.4f}.")
    if isinstance(svm_p50, (int, float)):
        base_help_parts.append(f"Độ trễ CPU p50: ~{svm_p50:.2f} ms/câu.")

    phobert_available = DEFAULT_PHOBERT_DIR.is_dir()
    model_options: dict[str, ModelKey] = {
        "🎯 Chính xác (khuyên dùng)": "phobert",
        "⚡ Siêu nhanh": "baseline",
    }
    default_index = 0 if phobert_available else 1

    selected_label = st.sidebar.radio(
        "Mức ưu tiên:",
        options=list(model_options.keys()),
        index=default_index,
        help=" ".join(phobert_help_parts) + " | " + " ".join(base_help_parts),
    )
    selected_key: ModelKey = model_options[selected_label]

    advanced_mode = st.sidebar.toggle("Chế độ nâng cao", value=False)
    baseline_path_input = str(DEFAULT_MODEL_PATH)
    phobert_dir_input = str(DEFAULT_PHOBERT_DIR)
    if advanced_mode:
        baseline_path_input = st.sidebar.text_input("Baseline artifact:", value=baseline_path_input)
        phobert_dir_input = st.sidebar.text_input("PhoBERT checkpoint dir:", value=phobert_dir_input)

    st.sidebar.markdown("---")
    with st.sidebar.expander("ℹ️ App này hoạt động thế nào?"):
        st.markdown(
            "App phân loại bình luận tiếng Việt thành 3 nhóm:\n"
            "- 😊 **Tích cực:** khen, hài lòng, cảm ơn, động viên\n"
            "- 😐 **Trung tính:** hỏi thông tin, mô tả, thái độ lưng chừng\n"
            "- 😞 **Tiêu cực:** chê, bực bội, thất vọng, phản đối\n\n"
            "**Lưu ý:** Máy có thể nhầm với câu **mỉa mai** hoặc **chỉ có emoji**.\n\n"
            "🔒 *Ứng dụng chạy hoàn toàn offline và không lưu bình luận của bạn.*"
        )

    try:
        bundle = get_cached_predictor(selected_key, baseline_path_input, phobert_dir_input)
        if bundle.get("fallback_reason"):
            st.toast(
                "Chưa thấy checkpoint PhoBERT trên máy — đã tự chuyển sang chế độ Siêu nhanh ⚡",
                icon="ℹ️",
            )
        return bundle, None
    except FileNotFoundError as err:
        return None, str(err)
    except Exception as err:
        return None, f"Không thể tải mô hình: {err}"


def render_result_card(
    user_text: str,
    result: dict[str, Any],
    latency_ms: float,
    bundle: dict[str, Any],
) -> None:
    label_id = int(result["label"])
    style = LABEL_STYLE[label_id]
    safe_quote = html.escape(user_text.strip())
    if len(safe_quote) > 220:
        safe_quote = safe_quote[:217] + "..."

    st.markdown(
        f"""
        <div class="result-card" style="background-color: {style['bg']}; border-left: 6px solid {style['color']};">
            <div class="result-header">
                <span class="result-emoji">{style['emoji']}</span>
                <div>
                    <p class="result-headline" style="color: {style['color']};">
                        Bình luận này có vẻ <strong>{style['name'].lower()}</strong>
                    </p>
                </div>
            </div>
            <div class="result-quote">“{safe_quote}”</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    confidence: float | None = result.get("confidence")
    if confidence is not None:
        verbal = _confidence_label(confidence)
        st.markdown(f"**Mức độ chắc chắn:** {verbal} (`{confidence * 100:.1f}%`)")
        st.progress(min(1.0, max(0.0, float(confidence))))
        st.caption(_confidence_note(bundle))
    else:
        st.caption(_confidence_note(bundle))

    probs: list[float] | None = result.get("probs")
    if probs and len(probs) == 3:
        st.markdown("**Phân bố xác suất 3 lớp:**")
        p_cols = st.columns(3)
        for idx, col in zip([0, 1, 2], p_cols):
            lbl = LABEL_STYLE[idx]
            col.markdown(f"{lbl['emoji']} {lbl['name']}: **`{probs[idx] * 100:.1f}%`**")
            col.progress(min(1.0, max(0.0, float(probs[idx]))))

    if (confidence is not None and confidence < 0.60) or _is_emoji_only(user_text):
        st.info("Câu này có thể mỉa mai, chỉ có emoji hoặc cần ngữ cảnh bài đăng — máy dễ đoán nhầm 🤔")

    st.caption(f"Mô hình: `{result['model_name']}` · Thời gian xử lý: `{latency_ms:.1f} ms`")


def render_single_tab(bundle: dict[str, Any] | None) -> None:
    if "single_input_text" not in st.session_state:
        st.session_state["single_input_text"] = ""
    if "history" not in st.session_state:
        st.session_state["history"] = []

    st.caption("Chọn nhanh một ví dụ để thử:")
    row1 = st.columns(3)
    for col, (chip_label, chip_text) in zip(row1, EXAMPLE_CHIPS[:3]):
        if col.button(chip_label, use_container_width=True, key=f"chip_{chip_label}"):
            st.session_state["single_input_text"] = chip_text
    row2 = st.columns(3)
    for col, (chip_label, chip_text) in zip(row2, EXAMPLE_CHIPS[3:]):
        if col.button(chip_label, use_container_width=True, key=f"chip_{chip_label}"):
            st.session_state["single_input_text"] = chip_text

    with st.form("single_comment_form", clear_on_submit=False):
        user_input = st.text_area(
            "Nội dung bình luận:",
            key="single_input_text",
            height=115,
            placeholder="Ví dụ: Shop giao nhanh ghê, đóng gói xinh xỉu luôn 🥰",
        )
        btn_col1, btn_col2, _ = st.columns([2, 1, 5])
        submitted = btn_col1.form_submit_button("✨ Phân tích cảm xúc", type="primary", use_container_width=True)
        cleared = btn_col2.form_submit_button("🧹 Xoá", use_container_width=True)

    if cleared:
        st.session_state["single_input_text"] = ""
        st.session_state.pop("last_single_result", None)
        st.rerun()

    if submitted:
        if bundle is None:
            st.error("Chưa tải được mô hình. Hãy chạy `python -m src.train_baseline` trước.")
        elif not user_input.strip():
            st.warning("Bạn chưa nhập nội dung bình luận nhé!")
        else:
            t0 = time.perf_counter()
            res = predict_detailed(user_input, bundle)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            entry = {
                "text": user_input.strip(),
                "result": res,
                "latency_ms": elapsed_ms,
                "bundle_meta": {
                    "backend": bundle.get("backend", "baseline"),
                    "calibrated": bool(bundle.get("calibrated", False)),
                    "temperature": bundle.get("temperature"),
                },
            }
            st.session_state["last_single_result"] = entry
            history: list[dict[str, Any]] = st.session_state["history"]
            history.insert(0, entry)
            st.session_state["history"] = history[:5]

    if "last_single_result" in st.session_state:
        last = st.session_state["last_single_result"]
        render_result_card(
            last["text"],
            last["result"],
            last["latency_ms"],
            last["bundle_meta"],
        )

    history_items: list[dict[str, Any]] = st.session_state.get("history", [])
    if len(history_items) > 1:
        st.markdown("#### 🕘 Lịch sử vừa thử (chỉ lưu trong phiên hiện tại)")
        for idx, item in enumerate(history_items):
            style = LABEL_STYLE[int(item["result"]["label"])]
            preview = item["text"] if len(item["text"]) <= 70 else item["text"][:67] + "..."
            if st.button(f"{style['emoji']} {preview}", key=f"hist_{idx}"):
                st.session_state["last_single_result"] = item
                st.rerun()


def render_batch_tab(bundle: dict[str, Any] | None, reports: dict[str, Any]) -> None:
    st.markdown(
        "**Cách dùng nhanh:** ① Chuẩn bị file CSV có cột chứa bình luận → "
        "② Tải file lên (hoặc dùng file mẫu) → ③ Xem biểu đồ & tải kết quả."
    )

    col_dl, col_demo, _ = st.columns([2, 2, 4])
    if DEMO_CSV_PATH.is_file():
        col_dl.download_button(
            label="📥 Tải file CSV mẫu",
            data=DEMO_CSV_PATH.read_bytes(),
            file_name="demo_sample.csv",
            mime="text/csv",
            use_container_width=True,
        )
    use_demo_csv = col_demo.checkbox(
        "Dùng luôn file mẫu (25 câu)",
        value=False,
        disabled=not DEMO_CSV_PATH.is_file(),
    )

    uploaded_file = st.file_uploader("Tải lên file CSV của bạn:", type=["csv"])

    df_input: pd.DataFrame | None = None
    if uploaded_file is not None:
        try:
            df_input = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Không đọc được file CSV: {exc}")
    elif use_demo_csv and DEMO_CSV_PATH.is_file():
        df_input = pd.read_csv(DEMO_CSV_PATH)

    if df_input is not None and not df_input.empty:
        default_col = _detect_default_text_column(df_input)
        text_col = st.selectbox(
            "Chọn cột chứa nội dung bình luận:",
            options=list(df_input.columns),
            index=list(df_input.columns).index(default_col),
        )

        raw_series = df_input[text_col].fillna("").astype(str)
        valid_mask = raw_series.str.strip().ne("")
        n_total = len(df_input)
        n_valid = int(valid_mask.sum())
        n_skipped = n_total - n_valid

        st.caption(f"Tổng số dòng: **{n_total}** ({n_valid} dòng hợp lệ, {n_skipped} dòng trống sẽ được bỏ qua).")
        st.dataframe(df_input.head(5), use_container_width=True, hide_index=True)

        if bundle is not None and bundle.get("backend") == "phobert" and n_valid > 200:
            p50_ms = float(
                reports.get("phobert_eval", {}).get("latency_cpu", {}).get("p50_ms", 107.0)
            )
            est_sec = (n_valid * p50_ms) / 1000.0
            st.info(
                f"Chế độ Chính xác (PhoBERT) trên CPU với {n_valid} bình luận ước tính mất khoảng "
                f"~{est_sec:.0f} giây. Bạn có thể chuyển sang ⚡ Siêu nhanh nếu muốn kết quả tức thì."
            )

        if st.button("🚀 Chạy phân tích toàn bộ file", type="primary"):
            if bundle is None:
                st.error("Chưa tải được mô hình.")
            elif n_valid == 0:
                st.warning("Không có dòng bình luận hợp lệ nào trong file.")
            else:
                df_valid = df_input[valid_mask].copy().reset_index(drop=True)
                texts = df_valid[text_col].astype(str).tolist()
                chunk_size = 32
                all_results: list[dict[str, Any]] = []

                progress = st.progress(0.0, text="Đang phân tích bình luận...")
                t0 = time.perf_counter()
                for start in range(0, len(texts), chunk_size):
                    chunk = texts[start : start + chunk_size]
                    all_results.extend(predict_batch(chunk, bundle, batch_size=chunk_size))
                    done = min(len(texts), start + len(chunk))
                    progress.progress(done / len(texts), text=f"Đã xử lý {done}/{len(texts)} bình luận...")
                total_sec = time.perf_counter() - t0
                progress.empty()

                df_valid["label_id"] = [r["label"] for r in all_results]
                df_valid["Nhãn"] = [f"{LABEL_STYLE[r['label']]['emoji']} {LABEL_STYLE[r['label']]['name']}" for r in all_results]
                df_valid["label_name"] = [LABEL_STYLE[r["label"]]["name"] for r in all_results]
                df_valid["confidence"] = [
                    round(float(r["confidence"]), 4) if r["confidence"] is not None else None
                    for r in all_results
                ]
                df_valid["model_name"] = [r["model_name"] for r in all_results]

                st.session_state["batch_result_df"] = df_valid
                st.session_state["batch_text_col"] = text_col
                st.session_state["batch_elapsed_sec"] = total_sec

    if "batch_result_df" in st.session_state:
        res_df: pd.DataFrame = st.session_state["batch_result_df"]
        res_text_col: str = st.session_state.get("batch_text_col", "text_raw")
        elapsed_sec: float = st.session_state.get("batch_elapsed_sec", 0.0)
        total = max(1, len(res_df))
        counts = res_df["label_id"].value_counts().to_dict()

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Tổng bình luận", len(res_df))
        k2.metric("😊 Tích cực", f"{counts.get(2, 0)} ({counts.get(2, 0) / total * 100:.0f}%)")
        k3.metric("😐 Trung tính", f"{counts.get(1, 0)} ({counts.get(1, 0) / total * 100:.0f}%)")
        k4.metric("😞 Tiêu cực", f"{counts.get(0, 0)} ({counts.get(0, 0) / total * 100:.0f}%)")
        k5.metric("⏱️ Thời gian", f"{elapsed_sec:.2f} s")

        chart_df = pd.DataFrame(
            [
                {
                    "Nhãn": f"{LABEL_STYLE[idx]['emoji']} {LABEL_STYLE[idx]['name']}",
                    "Số lượng": counts.get(idx, 0),
                    "Tỷ lệ (%)": round(counts.get(idx, 0) / total * 100.0, 1),
                    "Màu": LABEL_STYLE[idx]["color"],
                }
                for idx in [2, 1, 0]
            ]
        )
        bar_chart = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Nhãn:N", sort=[r["Nhãn"] for r in chart_df.to_dict("records")], title=None),
                y=alt.Y("Số lượng:Q", title="Số lượng bình luận"),
                color=alt.Color("Màu:N", scale=None, legend=None),
                tooltip=["Nhãn", "Số lượng", "Tỷ lệ (%)"],
            )
            .properties(height=250)
        )
        st.altair_chart(bar_chart, use_container_width=True)

        neg_df = res_df[res_df["label_id"] == 0].copy()
        if not neg_df.empty:
            st.markdown("#### ⚠️ Các bình luận tiêu cực cần chú ý (Top 5 độ tin cậy cao nhất)")
            top_neg = neg_df.sort_values(by="confidence", ascending=False, na_position="last").head(5)
            for _, row in top_neg.iterrows():
                conf_txt = f" ({row['confidence'] * 100:.1f}%)" if pd.notna(row["confidence"]) else ""
                st.markdown(f"- 😞 {row[res_text_col]}{conf_txt}")

        st.markdown("#### 📋 Bảng kết quả chi tiết")
        filter_labels = st.multiselect(
            "Lọc theo nhãn:",
            options=["Tích cực", "Trung tính", "Tiêu cực"],
            default=["Tích cực", "Trung tính", "Tiêu cực"],
        )
        filtered = res_df[res_df["label_name"].isin(filter_labels)]
        display_cols = [c for c in [res_text_col, "Nhãn", "confidence", "model_name"] if c in filtered.columns]
        st.dataframe(
            filtered[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                res_text_col: st.column_config.TextColumn("Bình luận", width="large"),
                "Nhãn": st.column_config.TextColumn("Cảm xúc", width="small"),
                "confidence": st.column_config.ProgressColumn(
                    "Độ tin cậy",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
                "model_name": st.column_config.TextColumn("Mô hình", width="medium"),
            },
        )

        export_cols = [c for c in res_df.columns if c != "Nhãn"]
        csv_bytes = res_df[export_cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Tải xuống kết quả (CSV)",
            data=csv_bytes,
            file_name="sentiment_predictions.csv",
            mime="text/csv",
        )


def render_tech_tab(reports: dict[str, Any]) -> None:
    st.subheader("Kết quả đánh giá In-Domain vs Out-of-Domain")
    st.caption(
        "Mọi số liệu và biểu đồ dưới đây được đọc trực tiếp từ thư mục `reports/` "
        "theo Evaluation Protocol v1.0 (tách riêng hai miền dữ liệu)."
    )

    phobert_eval = reports.get("phobert_eval")

    def _with_phobert(df_base: pd.DataFrame | None, split_key: str) -> pd.DataFrame | None:
        if df_base is None:
            return None
        df = df_base.copy()
        if phobert_eval and split_key in phobert_eval.get("splits", {}):
            s = phobert_eval["splits"][split_key]
            ci = s["macro_f1_ci"]
            row = pd.DataFrame(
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
            df = pd.concat([df, row], ignore_index=True)
        return df

    col_in, col_out = st.columns(2)
    with col_in:
        st.markdown("**1. In-Domain: UIT-VSFC test (n = 3,166)**")
        df_test = _with_phobert(reports.get("baseline_test"), "test")
        if df_test is not None:
            st.dataframe(df_test, use_container_width=True, hide_index=True)
        else:
            st.info("Chưa có `reports/baseline_summary_test.csv`.")

    with col_out:
        st.markdown("**2. Out-of-Domain: Social Holdout (n = 280 labeled)**")
        df_social = _with_phobert(reports.get("baseline_social"), "social")
        if df_social is not None:
            st.dataframe(df_social, use_container_width=True, hide_index=True)
        else:
            st.info("Chưa có `reports/baseline_summary_social.csv`.")

    # Confusion matrices rendered directly from JSON via Altair (independent of gitignored PNGs)
    cm_svm = reports.get("cm_svm_social", {}).get("overall", {}).get("confusion_matrix")
    cm_phobert = reports.get("cm_phobert_social", {}).get("overall", {}).get("confusion_matrix")
    if cm_svm or cm_phobert:
        st.markdown("**3. Confusion Matrix trên Social Holdout (vẽ trực tiếp từ JSON)**")
        c1, c2 = st.columns(2)
        if cm_svm:
            svm_f1 = reports["cm_svm_social"]["overall"]["macro_f1"]
            c1.altair_chart(
                _render_cm_altair(cm_svm, f"LinearSVC W07 (macro-F1 = {svm_f1:.4f})"),
                use_container_width=True,
            )
        if cm_phobert:
            pb_f1 = reports["cm_phobert_social"]["overall"]["macro_f1"]
            c2.altair_chart(
                _render_cm_altair(cm_phobert, f"PhoBERT-base-v2 (macro-F1 = {pb_f1:.4f})"),
                use_container_width=True,
            )

    if "calibration" in reports:
        cal = reports["calibration"]
        st.markdown("**4. Hiệu chuẩn độ tin cậy PhoBERT (Temperature Scaling trên validation)**")
        val_c = cal.get("validation", {})
        soc_c = cal.get("social_holdout_eval_only", {})
        cal_df = pd.DataFrame(
            [
                {
                    "Tập": "UIT-VSFC validation (fit T)",
                    "T": cal.get("temperature"),
                    "NLL trước": val_c.get("nll_before"),
                    "NLL sau": val_c.get("nll_after"),
                    "ECE trước": val_c.get("ece_before"),
                    "ECE sau": val_c.get("ece_after"),
                },
                {
                    "Tập": "Social Holdout (chỉ đánh giá)",
                    "T": cal.get("temperature"),
                    "NLL trước": soc_c.get("nll_before"),
                    "NLL sau": soc_c.get("nll_after"),
                    "ECE trước": soc_c.get("ece_before"),
                    "ECE sau": soc_c.get("ece_after"),
                },
            ]
        )
        st.dataframe(cal_df, use_container_width=True, hide_index=True)

    if "baseline_ablation" in reports:
        with st.expander("Xem bảng E4 Ablation Baseline (validation)"):
            st.dataframe(reports["baseline_ablation"], use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown(
        "**Hạn chế (Limitations):** Mô hình được huấn luyện trên UIT-VSFC (phản hồi sinh viên), "
        "nên vẫn gặp khó ở các câu **mỉa mai (sarcasm)**, **chỉ có emoji**, **viết không dấu hoàn toàn**, "
        "hoặc **phụ thuộc ngữ cảnh bài đăng ngoài**. Đánh giá trên `test` và `social` chỉ chạy một lần "
        "cho checkpoint thắng trên validation (`seed=123`)."
    )


def main() -> None:
    reports = load_report_metrics()
    bundle, load_error = render_sidebar(reports)

    st.title("💬 Đoán cảm xúc bình luận Tiếng Việt")
    st.markdown(
        "Dán một bình luận vào đây, mình sẽ đoán xem người viết đang **vui**, **buồn** hay **bình thường** nhé 😊"
    )

    if load_error:
        st.error(load_error)

    tab_single, tab_batch, tab_tech = st.tabs(
        ["💬 Thử một bình luận", "📂 Phân tích cả file", "🔬 Góc kỹ thuật"]
    )

    with tab_single:
        render_single_tab(bundle)
    with tab_batch:
        render_batch_tab(bundle, reports)
    with tab_tech:
        render_tech_tab(reports)


if __name__ == "__main__":
    main()
