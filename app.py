import pandas as pd
import streamlit as st

from src.inference import load_model, predict

# Cấu hình trang cơ bản
st.set_page_config(page_title="Phân loại cảm xúc Tiếng Việt", layout="centered")

# Tiêu đề ứng dụng
st.title("📊 Ứng dụng Phân loại Cảm xúc Bình luận")
st.markdown("Dự án Trí tuệ Nhân tạo - Nhóm 15")

# Sidebar để cấu hình (Chuẩn bị cho W07-W08)
st.sidebar.header("Cài đặt Mô hình")
model_choice = st.sidebar.selectbox(
    "Chọn mô hình phân loại:",
    ["Baseline (TF-IDF + Naive Bayes)", "PhoBERT (Đang phát triển)"]
)

# Chia giao diện thành 2 tab theo chuẩn đầu ra
tab_single, tab_batch = st.tabs(["📝 Dự đoán câu đơn", "📂 Dự đoán hàng loạt (CSV)"])

# --- TAB 1: DỰ ĐOÁN MỘT CÂU ---
with tab_single:
    st.subheader("Nhập bình luận cần phân tích")
    user_input = st.text_area("Nội dung bình luận:", height=100, placeholder="Ví dụ: Sản phẩm này rất tốt, tôi rất thích!")
    
    if st.button("Phân tích cảm xúc", type="primary"):
        if user_input.strip() == "":
            st.warning("Vui lòng nhập nội dung trước khi phân tích.")
        elif model_choice == "PhoBERT (Đang phát triển)":
            st.info("PhoBERT chưa được tích hợp. Hãy chọn baseline.")
        else:
            try:
                model = load_model()
            except FileNotFoundError as error:
                st.error(str(error))
            else:
                result = predict(user_input, model)
                labels = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}
                st.success(
                    f"Dự đoán: {labels[result['label']]} "
                    f"({result['label']}) — {result['model_name']}"
                )
                if result["confidence"] is None:
                    st.caption("Model này không cung cấp xác suất dự đoán.")
                else:
                    st.caption(f"Confidence (chưa hiệu chuẩn): {result['confidence']:.3f}")

# --- TAB 2: DỰ ĐOÁN TỪ FILE CSV ---
with tab_batch:
    st.subheader("Tải lên file CSV chứa dữ liệu")
    st.markdown("File CSV cần có cột tên là `text_raw`.")
    
    uploaded_file = st.file_uploader("Chọn file CSV:", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.write("Bản xem trước 5 dòng đầu tiên:")
            st.dataframe(df.head())
            
            if st.button("Chạy phân tích toàn bộ file"):
                st.info("Chức năng chạy hàng loạt sẽ được hoàn thiện trong các tuần tới.")
        except Exception as e:
            st.error(f"Lỗi khi đọc file: {e}")