# Sentiment-VN — Phân loại Cảm xúc Bình luận Tiếng Việt (3 lớp)

Dự án môn **Trí tuệ Nhân tạo (IT3160 — Nhóm 15)**: phân loại cảm xúc bình luận tiếng Việt trên mạng xã hội theo 3 nhãn chuẩn (`0 = negative`, `1 = neutral`, `2 = positive`), so sánh công bằng giữa họ **Baseline TF-IDF** và **PhoBERT-base-v2**, kèm ứng dụng demo **Streamlit** chạy hoàn toàn offline trên CPU.

---

## 1. Cấu trúc thư mục

```text
sentiment-vn/
├── app.py                        # Ứng dụng demo Streamlit (Câu đơn, CSV hàng loạt, Báo cáo)
├── configs/
│   ├── phobert_v1.json           # Cấu hình khởi điểm PhoBERT-base-v2 (Standard CE)
│   ├── phobert_v2_sqrt_balanced.json  # Cấu hình PhoBERT thắng cuộc (seed=123, sqrt_balanced)
│   └── teencode.json             # Từ điển chuẩn hóa teencode phiên bản hóa (65 mục)
├── data/
│   ├── vietnamese_students_feedback/  # UIT-VSFC (official train/val/test)
│   ├── social_test_pilot.csv     # Tập test mạng xã hội tự gán nhãn (test-only, 310 mẫu)
│   ├── hard_cases.csv            # 32 ví dụ khó kiểm tra định tính (không tính metric chính)
│   └── demo_sample.csv           # 25 bình luận ẩn danh dùng cho demo CSV
├── doc/
│   ├── sentiment_analysis_plan.md
│   ├── annotation_guidelines.md  # Quy ước gán nhãn v1.0 (đã chốt)
│   ├── evaluation_protocol.md    # Giao thức đánh giá v1.0 (đã chốt)
│   ├── project_overview.md       # Tổng quan toàn bộ kết quả & số liệu báo cáo
│   ├── project_review.md         # Rà soát chất lượng & checklist cải thiện
│   └── 01_eda_uit_vsfc.ipynb     # EDA UIT-VSFC
├── notebooks/
│   └── 02_phobert_colab_kaggle.ipynb  # Notebook tái lập toàn bộ thực nghiệm trên Colab/Kaggle
├── src/
│   ├── preprocessing.py          # Chuẩn hóa Unicode NFC, teencode, TF-IDF word/char
│   ├── train_baseline.py         # Huấn luyện W07 baselines & E4 ablation/GridSearch
│   ├── train_phobert.py          # Fine-tune & đánh giá vinai/phobert-base-v2
│   ├── phobert_inference.py      # Module inference độc lập cho PhoBERT (offline-safe)
│   ├── inference.py              # Unified Inference API (Baseline + PhoBERT + CPU fallback)
│   ├── evaluate.py               # Macro-F1, Bootstrap 95% CI, paired_bootstrap_diff, latency
│   ├── error_analysis.py         # Xuất dự đoán chuẩn protocol cho E0 Dummy + 3 baselines
│   └── load_social_test.py       # Kiểm định Cohen's Kappa và phân bố nhãn social holdout
├── reports/                      # Bảng kết quả, JSON metrics, error reports, confusion matrices
├── tests/
│   └── test_pipeline.py          # Kiểm thử tự động (contract, 25+ edge cases, fallback)
├── requirements.txt              # Gói cơ bản (Baseline + Streamlit + Evaluation + Pytest)
└── requirements-phobert.txt      # Gói bổ sung cho PhoBERT (PyTorch, Transformers, PyVi)
```

---

## 2. Dữ liệu, nguồn và quyền riêng tư

| Tập dữ liệu | Vai trò | Số mẫu | Ghi chú / Quyền sử dụng |
|---|---|---:|---|
| **UIT-VSFC** (`uitnlp/vietnamese_students_feedback`) | Train / Validation / Test (In-Domain) | 11,425 / 1,583 / 3,166 | Dùng **đúng split chính thức**, không tự chia lại; phản hồi sinh viên mất cân bằng lớp `neutral` (**4.0%** trên train: 458/11,425; **4.6%** trên val; **5.3%** trên test). |
| **Social Holdout** (`data/social_test_pilot.csv`) | Test-only (Out-of-Domain MXH) | 310 (`280 labeled`, `20 ambiguous`, `10 excluded`) | Hai thành viên gán nhãn độc lập theo `doc/annotation_guidelines.md` v1.0 (**Cohen's κ = 0.9002**); 92 neg / 93 neu / 95 pos; phủ Facebook, TikTok, YouTube, Instagram; đã ẩn danh (`@user`, `<name>`, `<phone>`, `<url>`). Bao gồm các bình luận đại diện được biên tập/chọn lọc theo phong cách MXH (có ghi nhận giới hạn ở mục 6). |
| **Hard Cases** (`data/hard_cases.csv`) | Kiểm tra định tính (stress test) | 32 (28 có nhãn) | Các ca cực đoan (phủ định, tiếng lóng, teencode, mỉa mai, emoji-only, không dấu); không gộp vào metric chính. |

**Cam kết quyền riêng tư & ToS:** Dự án không thực hiện scraping trái phép Facebook/TikTok/Instagram, không lưu PII (username, SĐT, link cá nhân) và ứng dụng demo chạy hoàn toàn offline trong bộ nhớ tạm.

---

## 3. Cài đặt môi trường

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 1) Cài đặt cơ bản (Baseline, Evaluation, Streamlit, Pytest)
pip install -r requirements.txt

# 2) (Tùy chọn) Cài bổ sung nếu muốn chạy PhoBERT trực tiếp trên máy local
pip install -r requirements-phobert.txt
```

> **Đặt checkpoint PhoBERT (cho chế độ offline):** Tải thư mục checkpoint đã đóng băng `phobert_v2_sqrt_balanced_seed123/` vào `artifacts/phobert_v2_sqrt_balanced_seed123/`. Nếu máy chưa có checkpoint này hoặc chưa cài `torch`/`pyvi`, ứng dụng Streamlit sẽ **tự động fallback về Baseline (CPU)** mà không bị lỗi.

---

## 4. Hướng dẫn tái lập thực nghiệm & chạy Demo

### 4.1 Huấn luyện Baseline (W07) và Ablation E4 (W09–W10)
```bash
# Chạy 3 baseline W07 (NB, LR, LinearSVC trên TF-IDF word 1-2) -> artifacts/baseline.joblib
python -m src.train_baseline

# Chạy E4 Ablation (word vs char_wb 3-5 vs word+char, emoji, teencode, GridSearch C trên val)
# Thêm --calibrate để bọc CalibratedClassifierCV (fit train-only)
python -m src.train_baseline --ablation --calibrate

# Xuất đầy đủ dự đoán chuẩn protocol + E0 Dummy + Confusion Matrix trên val
python -m src.error_analysis --splits val --eval-hard-cases --benchmark-latency
```

### 4.2 Fine-tune & đánh giá PhoBERT (khuyên chạy GPU trên Colab/Kaggle)
Xem và chạy trực tiếp notebook [`notebooks/02_phobert_colab_kaggle.ipynb`](notebooks/02_phobert_colab_kaggle.ipynb), hoặc chạy CLI:
```bash
# Smoke-test tách từ pyvi + 1 batch forward/backward
python -m src.train_phobert --smoke-test

# Fine-tune cấu hình tốt nhất (vinai/phobert-base-v2 + pyvi + sqrt_balanced train-only)
python -m src.train_phobert \
    --config configs/phobert_v1.json \
    --run-name phobert_v2_sqrt_balanced_seed123 \
    --class-weight sqrt_balanced \
    --seed 123 \
    --eval-splits val

# Đánh giá 1 lần cuối trên test & social từ checkpoint đã đóng băng (không train lại)
python -m src.train_phobert \
    --eval-only \
    --checkpoint-dir artifacts/phobert_v2_sqrt_balanced_seed123 \
    --eval-splits test social \
    --benchmark-cpu-latency
```

### 4.3 Kiểm định thống kê (`paired_bootstrap_diff`) & Chạy kiểm thử tự động
```bash
# So sánh PhoBERT vs LinearSVC trên Social Holdout
python -m src.evaluate \
    --pred reports/preds_phobert_v2_sqrt_balanced_seed123_social.csv \
    --compare reports/preds_svm_tfidf_word12_social.csv \
    --group-col source \
    --error-analysis \
    --out reports/final_compare_out_of_domain_social.json

# Chạy bộ kiểm thử tự động (schema, 25+ edge cases, CPU fallback)
pytest -q
```

### 4.4 Chạy ứng dụng Demo Streamlit (Offline CPU)
```bash
streamlit run app.py
```

---

## 5. Kết quả thực nghiệm chính

### 5.1 Độ ổn định Multi-seed, Ablation & Hiệu chuẩn trên `UIT-VSFC validation` (`n = 1,583`)
* **E4 Ablation Baseline (Calibrated LinearSVC / LR, `reports/baseline_ablation_val.csv`):**
  * W07 `svm_tfidf_word12` (chưa calibrate): `0.7716` (`F1-neu = 0.4463`)
  * `svm_word12_emoji_c1.0` (giữ dấu câu/emoji + token 1 ký tự, calibrated): `0.7855` (`F1-neu = 0.4860`)
  * **`svm_word_char_teencode_c0.5`** (`FeatureUnion` word+char_wb + teencode, calibrated): **`0.7940`** (`F1-neu = 0.5185`, lưu làm `artifacts/baseline.joblib` cho demo).
* **PhoBERT-base-v2 Multi-seed** (`vinai/phobert-base-v2` + `pyvi` word segmentation + `sqrt_balanced` train-only CE) qua 3 seed (`42`, `123`, `2024`):
  * **macro-F1:** **`0.8732 ± 0.0088`** (`F1-neg: 0.9621 ± 0.0023`, **`F1-neu: 0.6915 ± 0.0228`**, `F1-pos: 0.9660 ± 0.0021`).
* **PhoBERT Ablation (`seed=42`):** không tách từ `0.8598` → có tách từ (`pyvi`) `0.8629` → thêm `sqrt_balanced` **`0.8721`** (`F1-neu`: `0.6615` → `0.6866`).
* **Hiệu chuẩn Temperature Scaling (`reports/calibration_phobert.json`, fit chỉ trên validation):** `T = 1.5671` giúp giảm **Validation ECE** từ `0.0380` → **`0.0064`** (NLL `0.2342` → `0.1878`), và chuyển giao sang **Social Holdout** giảm **ECE** từ `0.1608` → **`0.1145`** (NLL `0.8730` → `0.6276`) mà **không làm thay đổi nhãn dự đoán (`macro-F1` giữ nguyên)**.

> *Lưu ý giao thức:* Kết quả trên `UIT-VSFC test` và `social_test_pilot.csv` bên dưới chỉ đánh giá **một checkpoint duy nhất** (`phobert_v2_sqrt_balanced_seed123`) được chọn theo `validation macro-F1` cao nhất (đúng quy tắc test chạy 1 lần).

### 5.2 Đánh giá cuối cùng — In-Domain (`UIT-VSFC test`, `n = 3,166`)
| Mô hình | macro-F1 [95% CI] | F1 neg | F1 neu | F1 pos | Accuracy |
|---|---|---|---|---|---|
| E0 Dummy (Majority) | `0.2229 [0.2182, 0.2281]` | `0.0000` | `0.0000` | `0.6686` | `0.5022` |
| Naive Bayes (TF-IDF word 1-2) | `0.5870 [0.5799, 0.5941]` | `0.8710` | `0.0000` | `0.8902` | `0.8575` |
| Logistic Regression (TF-IDF word 1-2) | `0.7251 [0.7036, 0.7482]` | `0.8943` | `0.3706` | `0.9106` | `0.8718` |
| LinearSVC (TF-IDF word 1-2) | `0.7343 [0.7078, 0.7613]` | `0.9145` | `0.3651` | `0.9234` | `0.8970` |
| **PhoBERT-base-v2 (`sqrt_balanced`, `seed=123`)** | **`0.8425 [0.8180, 0.8649]`** | **`0.9582`** | **`0.6096`** | **`0.9596`** | **`0.9428`** |

* *Paired Bootstrap (`PhoBERT − LinearSVC`):* **`+0.1081 [+0.0803, +0.1354], p = 0.0000`** (có ý nghĩa thống kê ở mức 95%).

### 5.3 Đánh giá cuối cùng — Out-of-Domain (`data/social_test_pilot.csv`, `n = 280` labeled)
| Mô hình | macro-F1 [95% CI] | F1 neg | F1 neu | F1 pos | Accuracy |
|---|---|---|---|---|---|
| E0 Dummy (Majority) | `0.1689 [0.1467, 0.1893]` | `0.0000` | `0.0000` | `0.5067` | `0.3393` |
| Naive Bayes (TF-IDF word 1-2) | `0.3021 [0.2572, 0.3452]` | `0.4940` | `0.0000` | `0.4122` | `0.3929` |
| LinearSVC (TF-IDF word 1-2) | `0.3751 [0.3185, 0.4328]` | `0.5325` | `0.1786` | `0.4143` | `0.4321` |
| Logistic Regression (TF-IDF word 1-2) | `0.3938 [0.3355, 0.4553]` | `0.5382` | `0.3293` | `0.3140` | `0.4286` |
| **PhoBERT-base-v2 (`sqrt_balanced`, `seed=123`)** | **`0.8134 [0.7695, 0.8562]`** | **`0.8000`** | **`0.7468`** | **`0.8934`** | **`0.8179`** |

* *Paired Bootstrap (`PhoBERT − LinearSVC`):* **`+0.4383 [+0.3720, +0.5050], p = 0.0000`** — chứng minh TF-IDF suy giảm nặng do domain shift (`-35.92` điểm), trong khi PhoBERT chuyển giao tốt sang miền mạng xã hội (`-2.91` điểm).

### 5.4 Độ trễ suy luận trên CPU (Latency Benchmark)
| Mô hình | p50 (ms/câu) | p95 (ms/câu) | Ghi chú |
|---|---:|---:|---|
| `svm_tfidf_word12` (CPU) | `0.75 ms` | `1.01 ms` | Siêu nhanh, dùng cho batch lớn / fallback |
| `lr_tfidf_word12` (CPU) | `1.12 ms` | `1.81 ms` | Nhanh, hỗ trợ `predict_proba` |
| `phobert_v2_sqrt_balanced_seed123` (CPU) | `106.8 ms` | `139.0 ms` | Gồm tách từ `pyvi` + forward pass; mượt cho câu đơn offline |

---

## 6. Giới hạn hiện tại (Limitations)

1. **Nguồn gốc tập Social Holdout:** `data/social_test_pilot.csv` (280 câu `labeled`) được nhóm chọn lọc/biên tập theo phong cách bình luận MXH và ẩn danh hóa theo guideline v1.0 để tránh scraping trái phép. Do có phần câu biên tập đại diện (và 3 lớp được thiết kế cân bằng ~1:1:1), con số `0.8134` có thể lạc quan hơn một phần so với luồng bình luận thô ngoài thực tế.
2. **Domain shift ở các ca cực đoan:** Trên bộ stress test `data/hard_cases.csv` (28 câu có nhãn), cả LinearSVC và PhoBERT mới đạt `16/28 (57.14%)` do UIT-VSFC không có dữ liệu huấn luyện về **mỉa mai (sarcasm)**, **chỉ có emoji** (`0/6` trên social), **viết không dấu hoàn toàn**, và **tiếng lóng đảo cực**.
3. **Độ lớn mẫu theo nhóm nhỏ:** Trên tập social holdout, nhóm Instagram (`n=38`) và một số cờ hiện tượng (`emoji_only=6`, `sarcasm=9`, `sympathy=8`) có support `< 20–30` mẫu nên khoảng tin cậy rộng, chỉ nên diễn giải định tính.
4. **Độ tin cậy trên miền ngoài:** Dù đã hiệu chuẩn PhoBERT bằng temperature scaling (`T = 1.5671` trên validation, giảm ECE từ `0.0380` → `0.0064`), trên miền mạng xã hội ECE vẫn còn `0.1145`; giao diện `app.py` hiển thị rõ ghi chú tham khảo và cảnh báo khi độ tin cậy thấp hoặc câu chỉ có emoji.
5. **Phụ thuộc ngữ cảnh ngoài:** Hệ thống phân loại độc lập từng câu bình luận (không đọc nội dung bài đăng/video gốc).
