#### Phân tích lỗi chi tiết — Mô hình: phobert_v2_sqrt_balanced_seed123 (social)

**1. Bảng thống kê lỗi theo hiện tượng ngôn ngữ (Flags):**

| Nhóm hiện tượng (Flag)   |   Số mẫu |   Số mẫu sai |   Tỷ lệ lỗi (%) |   Accuracy (%) |   Macro-F1 (%) | Cảnh báo cỡ mẫu   | Kiểu nhầm phổ biến nhất (Thực tế → Dự đoán)   |
|:-------------------------|---------:|-------------:|----------------:|---------------:|---------------:|:------------------|:----------------------------------------------|
| emoji_only               |        6 |            6 |          100    |           0    |           0    | n<30              | positive → neutral (3)                        |
| sarcasm                  |        9 |            5 |           55.56 |          44.44 |          61.54 | n<30              | negative → positive (5)                       |
| mixed                    |       23 |            8 |           34.78 |          65.22 |          50.17 | n<30              | neutral → negative (4)                        |
| spam                     |       10 |            3 |           30    |          70    |          82.35 | n<30              | neutral → positive (3)                        |
| code_mix                 |       39 |           10 |           25.64 |          74.36 |          72.24 |                   | neutral → negative (6)                        |
| no_diacritics            |       10 |            2 |           20    |          80    |          77.46 | n<30              | positive → negative (1)                       |
| sympathy                 |        8 |            1 |           12.5  |          87.5  |          85.45 | n<30              | negative → positive (1)                       |
| normal_clean             |      153 |           19 |           12.42 |          87.58 |          87.66 |                   | neutral → negative (19)                       |
| teencode                 |       32 |            3 |            9.38 |          90.62 |          83.41 |                   | positive → negative (2)                       |
| rhetorical_question      |        8 |            0 |            0    |         100    |         100    | n<30              | Không có lỗi                                  |


**2. Hiệu năng theo nền tảng mạng xã hội (Source):**

| Nền tảng (Source)   |   Số mẫu |   Số mẫu sai |   Accuracy (%) |   Macro-F1 (%) | Cảnh báo cỡ mẫu   |
|:--------------------|---------:|-------------:|---------------:|---------------:|:------------------|
| instagram           |       38 |            9 |          76.32 |          72.93 |                   |
| tiktok              |       77 |           17 |          77.92 |          77.21 |                   |
| facebook            |       94 |           17 |          81.91 |          81.64 |                   |
| youtube             |       71 |            8 |          88.73 |          88.76 |                   |


**3. Một số ví dụ dự đoán sai điển hình (Top 10 mẫu):**

| id    | source    | text_raw                                                                | true_name   | pred_name   |   confidence | flags                  |
|:------|:----------|:------------------------------------------------------------------------|:------------|:------------|-------------:|:-----------------------|
| SM015 | tiktok    | Mlem mlem, nhìn thôi đã thấy thèm rồi 😍                                | positive    | negative    |       0.9926 | teencode               |
| SM027 | tiktok    | u la troi sao ma de thuong du vay ne                                    | positive    | negative    |       0.987  | no_diacritics|teencode |
| SM054 | youtube   | Lúc đầu nghe không quen lắm mà nghe tới lần thứ 3 là nghiện luôn        | positive    | negative    |       0.7911 | mixed                  |
| SM056 | instagram | 😍❤️👏                                                                  | positive    | neutral     |       0.9771 | emoji_only             |
| SM057 | facebook  | 🥰🥰🥰👍👍                                                              | positive    | neutral     |       0.9756 | emoji_only             |
| SM058 | tiktok    | 👏👏👏🔥                                                                | positive    | neutral     |       0.9771 | emoji_only             |
| SM084 | tiktok    | Mua trúng hàng cận date, còn đúng 1 tuần nữa là hết hạn sử dụng 😡      | negative    | positive    |       0.9305 | code_mix               |
| SM101 | youtube   | Giỏi lắm, thông minh lắm, phá banh hết cả cái máy của người ta rồi 👏🙃 | negative    | positive    |       0.9972 | sarcasm                |
| SM102 | tiktok    | Hàng chất lượng cao thật sự, mới cắm điện 5 giây đã nổ cái đùng 🤡      | negative    | positive    |       0.5947 | sarcasm                |
| SM104 | facebook  | Chăm sóc khách hàng đỉnh ghê, khách báo lỗi cái là chặn số luôn 🙃      | negative    | positive    |       0.997  | sarcasm                |