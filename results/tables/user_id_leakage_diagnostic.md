# Chẩn đoán Rò rỉ Định danh Người dùng (User-ID Group Leakage Diagnostic — Loại khỏi Bảng SOTA)

> **Cảnh báo phương pháp luận:** Biến thể `BiGCN-Plus-UserID` sử dụng ma trận nhân tần suất tài khoản $w_u K_{\text{user}}$. Khi chia ngẫu nhiên theo cây sự kiện (`Stratified 5-Fold`), cùng một User-ID có thể xuất hiện ở cả Train và Test, khiến mô hình ghi nhớ hành vi tài khoản thay vì học tín hiệu lan truyền tổng quát. Kết quả dưới đây **chỉ phục vụ giải phẫu cảnh báo rò rỉ (Group Leakage)** và bị **loại bỏ hoàn toàn khỏi bảng đối sánh SOTA quốc tế**.

| Dataset | Runs | `BiGCN-Plus-Clean` Acc | `BiGCN-Plus-UserID` Acc | Độ thổi phồng ảo ΔAcc | `BiGCN-Plus-Clean` F1 | `BiGCN-Plus-UserID` F1 | Độ thổi phồng ảo ΔF1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Twitter15 | 25 | 0.85181 | 0.88054 | +0.02872 | 0.85196 | 0.88035 | +0.02839 |
| Twitter16 | 25 | 0.86408 | 0.88558 | +0.02150 | 0.86460 | 0.88568 | +0.02108 |
