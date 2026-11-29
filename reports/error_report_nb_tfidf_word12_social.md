#### Phân tích lỗi chi tiết — Mô hình: nb_tfidf_word12 (social)

**1. Bảng thống kê lỗi theo hiện tượng ngôn ngữ (Flags):**

| Nhóm hiện tượng (Flag)   |   Số mẫu |   Số mẫu sai |   Tỷ lệ lỗi (%) |   Accuracy (%) |   Macro-F1 (%) | Cảnh báo cỡ mẫu   | Kiểu nhầm phổ biến nhất (Thực tế → Dự đoán)   |
|:-------------------------|---------:|-------------:|----------------:|---------------:|---------------:|:------------------|:----------------------------------------------|
| spam                     |       10 |           10 |          100    |           0    |           0    | n<30              | neutral → negative (10)                       |
| no_diacritics            |       10 |            7 |           70    |          30    |          15.38 | n<30              | positive → negative (5)                       |
| mixed                    |       23 |           16 |           69.57 |          30.43 |          15.56 | n<30              | positive → negative (9)                       |
| code_mix                 |       39 |           26 |           66.67 |          33.33 |          25.6  |                   | neutral → negative (14)                       |
| normal_clean             |      153 |          100 |           65.36 |          34.64 |          29.86 |                   | neutral → negative (64)                       |
| teencode                 |       32 |           16 |           50    |          50    |          33.19 |                   | positive → negative (14)                      |
| emoji_only               |        6 |            3 |           50    |          50    |          33.33 | n<30              | negative → positive (3)                       |
| sarcasm                  |        9 |            3 |           33.33 |          66.67 |          80    | n<30              | negative → positive (3)                       |
| sympathy                 |        8 |            2 |           25    |          75    |          42.86 | n<30              | positive → negative (2)                       |
| rhetorical_question      |        8 |            0 |            0    |         100    |         100    | n<30              | Không có lỗi                                  |


**2. Hiệu năng theo nền tảng mạng xã hội (Source):**

| Nền tảng (Source)   |   Số mẫu |   Số mẫu sai |   Accuracy (%) |   Macro-F1 (%) | Cảnh báo cỡ mẫu   |
|:--------------------|---------:|-------------:|---------------:|---------------:|:------------------|
| tiktok              |       77 |           47 |          38.96 |          25.84 |                   |
| youtube             |       71 |           44 |          38.03 |          28.16 |                   |
| facebook            |       94 |           57 |          39.36 |          32.2  |                   |
| instagram           |       38 |           22 |          42.11 |          33.67 |                   |


**3. Một số ví dụ dự đoán sai điển hình (Top 10 mẫu):**

| id    | source    | text_raw                                                           | true_name   | pred_name   |   confidence | flags                  |
|:------|:----------|:-------------------------------------------------------------------|:------------|:------------|-------------:|:-----------------------|
| SM002 | tiktok    | Đỉnh của chóp luôn shop ơi, 10 điểm ko có nhưng                    | positive    | negative    |       0.605  | teencode               |
| SM004 | tiktok    | Giao hàng siêu nhanh, mới đặt hôm qua nay đã nhận đc rồi           | positive    | negative    |       0.9096 | teencode               |
| SM006 | facebook  | san pham tot lam nha mn, nen mua                                   | positive    | negative    |       0.5046 | no_diacritics|teencode |
| SM007 | youtube   | Xịn sò con bò, đáng đồng tiền bát gạo thật sự                      | positive    | negative    |       0.6012 | nan                    |
| SM009 | youtube   | Nhạc cuốn vcl, nghe đi nghe lại từ sáng tới giờ ko chán            | positive    | negative    |       0.7347 | teencode               |
| SM010 | facebook  | Chúc mừng gia đình <name> nhé, nhìn bé cưng quá đi mất ❤️          | positive    | negative    |       0.5987 | nan                    |
| SM011 | facebook  | Tuyet voi qua ad oi, ung ho shop dai dai                           | positive    | negative    |       0.644  | no_diacritics          |
| SM012 | instagram | Mê cái vibe của quán này thực sự, nhạc chill mà đồ uống cũng ổn áp | positive    | negative    |       0.8023 | code_mix               |
| SM013 | tiktok    | Món này ăn cũng không tệ, nước chấm pha vừa miệng phết             | positive    | negative    |       0.8285 | nan                    |
| SM014 | youtube   | Giọng hát live đỉnh dữ thần, nuốt đĩa luôn rồi 👏                  | positive    | negative    |       0.524  | nan                    |