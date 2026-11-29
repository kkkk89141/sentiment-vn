# sentiment-vn

## Chạy baseline W07

Từ thư mục gốc repo, huấn luyện Naive Bayes, Logistic Regression và LinearSVC trên train; chọn model bằng macro-F1 trên validation:

```bash
python -m src.train_baseline
```

Artifact được lưu tại `artifacts/baseline.joblib`, metric validation tại `reports/baseline_validation.json`. Tập test không được dùng để chọn model. Sau khi huấn luyện, chạy demo:

```bash
streamlit run app.py
```

Baseline dùng TF-IDF word n-gram (1, 2) và chuẩn hóa Unicode NFC/whitespace. Đây là mốc đơn giản, chưa có tách từ tiếng Việt; confidence chỉ được hiển thị với model hỗ trợ `predict_proba` và chưa được hiệu chuẩn.