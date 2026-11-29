#### Phân tích lỗi chi tiết — Mô hình: lr_tfidf_word12 (social)

**1. Bảng thống kê lỗi theo hiện tượng ngôn ngữ (Flags):**

| Nhóm hiện tượng (Flag)   |   Số mẫu |   Số mẫu sai |   Tỷ lệ lỗi (%) |   Accuracy (%) |   Macro-F1 (%) | Cảnh báo cỡ mẫu   | Kiểu nhầm phổ biến nhất (Thực tế → Dự đoán)   |
|:-------------------------|---------:|-------------:|----------------:|---------------:|---------------:|:------------------|:----------------------------------------------|
| emoji_only               |        6 |            6 |          100    |           0    |           0    | n<30              | positive → neutral (3)                        |
| no_diacritics            |       10 |            8 |           80    |          20    |          17.86 | n<30              | positive → neutral (3)                        |
| spam                     |       10 |            8 |           80    |          20    |          33.33 | n<30              | neutral → negative (7)                        |
| mixed                    |       23 |           17 |           73.91 |          26.09 |          13.79 | n<30              | positive → negative (9)                       |
| teencode                 |       32 |           21 |           65.62 |          34.38 |          30.82 |                   | positive → neutral (8)                        |
| code_mix                 |       39 |           24 |           61.54 |          38.46 |          35.76 |                   | neutral → negative (9)                        |
| normal_clean             |      153 |           84 |           54.9  |          45.1  |          43.92 |                   | neutral → negative (42)                       |
| sarcasm                  |        9 |            3 |           33.33 |          66.67 |          80    | n<30              | negative → positive (2)                       |
| sympathy                 |        8 |            2 |           25    |          75    |          42.86 | n<30              | positive → negative (2)                       |
| rhetorical_question      |        8 |            1 |           12.5  |          87.5  |          93.33 | n<30              | negative → neutral (1)                        |


**2. Hiệu năng theo nền tảng mạng xã hội (Source):**

| Nền tảng (Source)   |   Số mẫu |   Số mẫu sai |   Accuracy (%) |   Macro-F1 (%) | Cảnh báo cỡ mẫu   |
|:--------------------|---------:|-------------:|---------------:|---------------:|:------------------|
| tiktok              |       77 |           48 |          37.66 |          31.65 |                   |
| facebook            |       94 |           54 |          42.55 |          39.39 |                   |
| youtube             |       71 |           37 |          47.89 |          43.72 |                   |
| instagram           |       38 |           21 |          44.74 |          43.99 |                   |


**3. Một số ví dụ dự đoán sai điển hình (Top 10 mẫu):**

| id    | source    | text_raw                                                  | true_name   | pred_name   |   confidence | flags                  |
|:------|:----------|:----------------------------------------------------------|:------------|:------------|-------------:|:-----------------------|
| SM002 | tiktok    | Đỉnh của chóp luôn shop ơi, 10 điểm ko có nhưng           | positive    | neutral     |       0.5169 | teencode               |
| SM003 | facebook  | Hàng đẹp vl, đóng gói cẩn thận lắm nha                    | positive    | neutral     |       0.3597 | teencode               |
| SM004 | tiktok    | Giao hàng siêu nhanh, mới đặt hôm qua nay đã nhận đc rồi  | positive    | negative    |       0.7984 | teencode               |
| SM005 | instagram | tui thề là cái áo này mặc lên xinh xỉu luôn á trờiii      | positive    | neutral     |       0.4328 | teencode               |
| SM006 | facebook  | san pham tot lam nha mn, nen mua                          | positive    | neutral     |       0.5227 | no_diacritics|teencode |
| SM007 | youtube   | Xịn sò con bò, đáng đồng tiền bát gạo thật sự             | positive    | negative    |       0.404  | nan                    |
| SM008 | youtube   | Video hữu ích quá, cảm ơn anh <name> đã chia sẻ ạ!        | positive    | neutral     |       0.6648 | nan                    |
| SM009 | youtube   | Nhạc cuốn vcl, nghe đi nghe lại từ sáng tới giờ ko chán   | positive    | negative    |       0.7075 | teencode               |
| SM010 | facebook  | Chúc mừng gia đình <name> nhé, nhìn bé cưng quá đi mất ❤️ | positive    | negative    |       0.6338 | nan                    |
| SM011 | facebook  | Tuyet voi qua ad oi, ung ho shop dai dai                  | positive    | negative    |       0.4771 | no_diacritics          |