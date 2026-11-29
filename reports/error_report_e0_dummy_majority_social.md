#### Phân tích lỗi chi tiết — Mô hình: e0_dummy_majority (social)

**1. Bảng thống kê lỗi theo hiện tượng ngôn ngữ (Flags):**

| Nhóm hiện tượng (Flag)   |   Số mẫu |   Số mẫu sai |   Tỷ lệ lỗi (%) |   Accuracy (%) |   Macro-F1 (%) | Cảnh báo cỡ mẫu   | Kiểu nhầm phổ biến nhất (Thực tế → Dự đoán)   |
|:-------------------------|---------:|-------------:|----------------:|---------------:|---------------:|:------------------|:----------------------------------------------|
| spam                     |       10 |           10 |          100    |           0    |           0    | n<30              | neutral → positive (10)                       |
| sarcasm                  |        9 |            9 |          100    |           0    |           0    | n<30              | negative → positive (9)                       |
| rhetorical_question      |        8 |            8 |          100    |           0    |           0    | n<30              | negative → positive (8)                       |
| sympathy                 |        8 |            6 |           75    |          25    |          20    | n<30              | negative → positive (6)                       |
| normal_clean             |      153 |          103 |           67.32 |          32.68 |          16.42 |                   | neutral → positive (64)                       |
| code_mix                 |       39 |           25 |           64.1  |          35.9  |          17.61 |                   | neutral → positive (14)                       |
| mixed                    |       23 |           14 |           60.87 |          39.13 |          18.75 | n<30              | negative → positive (8)                       |
| no_diacritics            |       10 |            5 |           50    |          50    |          22.22 | n<30              | negative → positive (3)                       |
| emoji_only               |        6 |            3 |           50    |          50    |          33.33 | n<30              | negative → positive (3)                       |
| teencode                 |       32 |           13 |           40.62 |          59.38 |          24.84 |                   | negative → positive (11)                      |


**2. Hiệu năng theo nền tảng mạng xã hội (Source):**

| Nền tảng (Source)   |   Số mẫu |   Số mẫu sai |   Accuracy (%) |   Macro-F1 (%) | Cảnh báo cỡ mẫu   |
|:--------------------|---------:|-------------:|---------------:|---------------:|:------------------|
| facebook            |       94 |           64 |          31.91 |          16.13 |                   |
| tiktok              |       77 |           52 |          32.47 |          16.34 |                   |
| youtube             |       71 |           47 |          33.8  |          16.84 |                   |
| instagram           |       38 |           22 |          42.11 |          19.75 |                   |


**3. Một số ví dụ dự đoán sai điển hình (Top 10 mẫu):**

| id    | source   | text_raw                                                            | true_name   | pred_name   |   confidence | flags                  |
|:------|:---------|:--------------------------------------------------------------------|:------------|:------------|-------------:|:-----------------------|
| SM059 | facebook | Ko đc như quảng cáo, thất vọng thật sự                              | negative    | positive    |            1 | teencode               |
| SM060 | tiktok   | Hàng dởm vl, mặc đúng 1 lần đã bung chỉ tưa lưa                     | negative    | positive    |            1 | teencode               |
| SM061 | facebook | Treoo đầu dê bán thịt chó à, đặt màu đen giao màu hồng??            | negative    | positive    |            1 | nan                    |
| SM062 | tiktok   | Phí tiền, mua về vứt xó chứ không xài được gì hết                   | negative    | positive    |            1 | nan                    |
| SM063 | facebook | Thái độ nhân viên lồi lõm cực kỳ, hỏi không thèm trả lời khách      | negative    | positive    |            1 | nan                    |
| SM064 | tiktok   | do nhu hach, khuyên thật lòng mn đừng nên mua kẻo tiền mất tật mang | negative    | positive    |            1 | no_diacritics|teencode |
| SM065 | youtube  | Nội dung nhảm nhí, câu view rẻ tiền, tốn 10 phút cuộc đời           | negative    | positive    |            1 | code_mix               |
| SM066 | youtube  | Hát live chán ốm, toàn thở với chênh phô mà cũng đòi làm ca sĩ      | negative    | positive    |            1 | code_mix               |
| SM067 | tiktok   | Giao hàng lâu vcl, ngâm đơn cả tuần trời ko chịu gửi                | negative    | positive    |            1 | teencode               |
| SM068 | facebook | Đồ ăn nguội ngắt, mặn chát như đổ cả gói muối vào vậy               | negative    | positive    |            1 | nan                    |