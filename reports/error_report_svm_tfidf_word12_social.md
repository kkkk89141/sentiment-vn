#### Phân tích lỗi chi tiết — Mô hình: svm_tfidf_word12 (social)

**1. Bảng thống kê lỗi theo hiện tượng ngôn ngữ (Flags):**

| Nhóm hiện tượng (Flag)   |   Số mẫu |   Số mẫu sai |   Tỷ lệ lỗi (%) |   Accuracy (%) |   Macro-F1 (%) | Cảnh báo cỡ mẫu   | Kiểu nhầm phổ biến nhất (Thực tế → Dự đoán)   |
|:-------------------------|---------:|-------------:|----------------:|---------------:|---------------:|:------------------|:----------------------------------------------|
| spam                     |       10 |            9 |           90    |          10    |          18.18 | n<30              | neutral → negative (8)                        |
| code_mix                 |       39 |           26 |           66.67 |          33.33 |          29.63 |                   | neutral → negative (9)                        |
| mixed                    |       23 |           14 |           60.87 |          39.13 |          24.44 | n<30              | positive → negative (8)                       |
| no_diacritics            |       10 |            6 |           60    |          40    |          33.33 | n<30              | positive → neutral (3)                        |
| normal_clean             |      153 |           91 |           59.48 |          40.52 |          38.25 |                   | neutral → negative (54)                       |
| emoji_only               |        6 |            3 |           50    |          50    |          33.33 | n<30              | positive → negative (3)                       |
| teencode                 |       32 |           15 |           46.88 |          53.12 |          47.75 |                   | positive → negative (10)                      |
| sarcasm                  |        9 |            4 |           44.44 |          55.56 |          71.43 | n<30              | negative → positive (4)                       |
| sympathy                 |        8 |            2 |           25    |          75    |          42.86 | n<30              | positive → negative (2)                       |
| rhetorical_question      |        8 |            1 |           12.5  |          87.5  |          93.33 | n<30              | negative → neutral (1)                        |


**2. Hiệu năng theo nền tảng mạng xã hội (Source):**

| Nền tảng (Source)   |   Số mẫu |   Số mẫu sai |   Accuracy (%) |   Macro-F1 (%) | Cảnh báo cỡ mẫu   |
|:--------------------|---------:|-------------:|---------------:|---------------:|:------------------|
| tiktok              |       77 |           45 |          41.56 |          33.03 |                   |
| youtube             |       71 |           41 |          42.25 |          36.78 |                   |
| facebook            |       94 |           53 |          43.62 |          38.81 |                   |
| instagram           |       38 |           20 |          47.37 |          41.55 |                   |


**3. Một số ví dụ dự đoán sai điển hình (Top 10 mẫu):**

| id    | source    | text_raw                                                           | true_name   | pred_name   |   confidence | flags                  |
|:------|:----------|:-------------------------------------------------------------------|:------------|:------------|-------------:|:-----------------------|
| SM002 | tiktok    | Đỉnh của chóp luôn shop ơi, 10 điểm ko có nhưng                    | positive    | negative    |          nan | teencode               |
| SM004 | tiktok    | Giao hàng siêu nhanh, mới đặt hôm qua nay đã nhận đc rồi           | positive    | negative    |          nan | teencode               |
| SM006 | facebook  | san pham tot lam nha mn, nen mua                                   | positive    | neutral     |          nan | no_diacritics|teencode |
| SM007 | youtube   | Xịn sò con bò, đáng đồng tiền bát gạo thật sự                      | positive    | negative    |          nan | nan                    |
| SM008 | youtube   | Video hữu ích quá, cảm ơn anh <name> đã chia sẻ ạ!                 | positive    | neutral     |          nan | nan                    |
| SM009 | youtube   | Nhạc cuốn vcl, nghe đi nghe lại từ sáng tới giờ ko chán            | positive    | negative    |          nan | teencode               |
| SM010 | facebook  | Chúc mừng gia đình <name> nhé, nhìn bé cưng quá đi mất ❤️          | positive    | negative    |          nan | nan                    |
| SM011 | facebook  | Tuyet voi qua ad oi, ung ho shop dai dai                           | positive    | negative    |          nan | no_diacritics          |
| SM012 | instagram | Mê cái vibe của quán này thực sự, nhạc chill mà đồ uống cũng ổn áp | positive    | neutral     |          nan | code_mix               |
| SM013 | tiktok    | Món này ăn cũng không tệ, nước chấm pha vừa miệng phết             | positive    | negative    |          nan | nan                    |