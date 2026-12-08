# Đánh giá Định lượng Kịch bản What-If & Độ trung thực Giải thích XAI ($\phi_{c,j}$)

## Phần 1. Độ nhạy hình thái qua 4 kịch bản What-If (trên toàn bộ tập kiểm thử chưa từng thấy)

| Dataset | Kịch bản | Đỉnh / Sâu / Trễ max | Mean P(NR/FR/TR/UR) | TVD Tổng (vs root) | TVD B1 | TVD B2 | TVD B3 | Tỷ lệ đổi nhãn |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Twitter15 | `root_only` | 1 / 0 / 0.0p | 0.054 / 0.213 / 0.316 / 0.417 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00% |
| Twitter15 | `flat_star` | 65 / 1 / 46.3p | 0.129 / 0.236 / 0.293 / 0.342 | 0.1457 | 0.1297 | 0.3782 | 0.0593 | 13.42% |
| Twitter15 | `deep_viral` | 120 / 4 / 65.6p | 0.012 / 0.205 / 0.270 / 0.513 | 0.1038 | 0.1730 | 0.3311 | 0.0305 | 11.07% |
| Twitter15 | `slow_sparse` | 14 / 4 / 780.0p | 0.005 / 0.218 / 0.274 / 0.502 | 0.1021 | 0.1162 | 0.2988 | 0.0939 | 10.40% |
| Twitter16 | `root_only` | 1 / 0 / 0.0p | 0.081 / 0.290 / 0.322 / 0.308 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00% |
| Twitter16 | `flat_star` | 65 / 1 / 46.3p | 0.122 / 0.260 / 0.292 / 0.325 | 0.1190 | 0.1095 | 0.3623 | 0.0543 | 10.98% |
| Twitter16 | `deep_viral` | 120 / 4 / 65.6p | 0.036 / 0.294 / 0.313 / 0.357 | 0.0613 | 0.1149 | 0.3056 | 0.0680 | 11.59% |
| Twitter16 | `slow_sparse` | 14 / 4 / 780.0p | 0.014 / 0.352 / 0.251 / 0.383 | 0.1419 | 0.0796 | 0.3484 | 0.0605 | 14.63% |

## Phần 2. Kiểm chứng độ trung thực từ khóa XAI $\phi_{c,j}$ (Comprehensiveness / Deletion vs Random Control)

| Dataset | Top-k | Số mẫu | $\Delta P$ Top-k (Tổng) | $\Delta P$ Ngẫu nhiên | Tỷ số | Tỷ lệ lật nhãn Top-k / Ngẫu nhiên | Wilcoxon p (Tổng) | $\Delta P$ Top-k / Rand (Nhánh 3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Twitter15 | k=1 | 296 | +0.0987 | +0.0163 | 6.05x | 12.50% / 2.84% | 7.972e-47 | +0.0978 / +0.0204 |
| Twitter15 | k=3 | 296 | +0.2828 | +0.0452 | 6.25x | 35.14% / 6.01% | 1.264e-45 | +0.2101 / +0.0459 |
| Twitter15 | k=5 | 296 | +0.4271 | +0.0968 | 4.41x | 49.66% / 11.08% | 4.091e-48 | +0.2838 / +0.0798 |
| Twitter16 | k=1 | 163 | +0.0903 | +0.0145 | 6.21x | 13.50% / 3.07% | 6.164e-23 | +0.1009 / +0.0222 |
| Twitter16 | k=3 | 163 | +0.2495 | +0.0524 | 4.76x | 27.61% / 6.75% | 2.460e-26 | +0.2288 / +0.0578 |
| Twitter16 | k=5 | 163 | +0.3792 | +0.0990 | 3.83x | 41.10% / 9.94% | 4.041e-27 | +0.2992 / +0.0830 |

## Phần 3. Ví dụ thực tế minh họa dịch chuyển xác suất qua 4 kịch bản What-If

| Dataset | Nhãn thật (ID) | Top từ khóa $\phi_{c,j}$ | Kịch bản | Nhãn dự đoán | P(Lớp thật) | P(B1 / B2 / B3 lớp thật) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Twitter15 | NR (`690954487322796032`) | more (+0.011), url (+0.009), than (+0.007), more than (+0.006), for (+0.005) | `root_only` | `NR` | 0.5756 | 0.900 / 0.123 / 0.512 |
| Twitter15 | NR (`690954487322796032`) | more (+0.011), url (+0.009), than (+0.007), more than (+0.006), for (+0.005) | `flat_star` | `NR` | 0.9762 | 0.998 / 0.976 / 0.559 |
| Twitter15 | NR (`690954487322796032`) | more (+0.011), url (+0.009), than (+0.007), more than (+0.006), for (+0.005) | `deep_viral` | `UR` | 0.1185 | 0.165 / 0.006 / 0.548 |
| Twitter15 | NR (`690954487322796032`) | more (+0.011), url (+0.009), than (+0.007), more than (+0.006), for (+0.005) | `slow_sparse` | `UR` | 0.0725 | 0.262 / 0.002 / 0.302 |
| Twitter15 | FR (`529857740059860992`) | obama (+0.013), home (+0.012), at home (+0.012), stay (+0.010), stay at (+0.008) | `root_only` | `FR` | 0.6070 | 0.542 / 0.566 / 0.615 |
| Twitter15 | FR (`529857740059860992`) | obama (+0.013), home (+0.012), at home (+0.012), stay (+0.010), stay at (+0.008) | `flat_star` | `FR` | 0.8816 | 0.919 / 0.910 / 0.654 |
| Twitter15 | FR (`529857740059860992`) | obama (+0.013), home (+0.012), at home (+0.012), stay (+0.010), stay at (+0.008) | `deep_viral` | `UR` | 0.4641 | 0.347 / 0.326 / 0.649 |
| Twitter15 | FR (`529857740059860992`) | obama (+0.013), home (+0.012), at home (+0.012), stay (+0.010), stay at (+0.008) | `slow_sparse` | `FR` | 0.5662 | 0.387 / 0.586 / 0.689 |
| Twitter15 | TR (`514098803347951616`) | missing afghan (+0.011), canada (+0.009), afghan soldiers (+0.007), 3 (+0.007), found (+0.007) | `root_only` | `TR` | 0.8240 | 0.971 / 0.311 / 0.709 |
| Twitter15 | TR (`514098803347951616`) | missing afghan (+0.011), canada (+0.009), afghan soldiers (+0.007), 3 (+0.007), found (+0.007) | `flat_star` | `TR` | 0.9664 | 0.996 / 0.937 / 0.766 |
| Twitter15 | TR (`514098803347951616`) | missing afghan (+0.011), canada (+0.009), afghan soldiers (+0.007), 3 (+0.007), found (+0.007) | `deep_viral` | `TR` | 0.5871 | 0.585 / 0.418 / 0.690 |
| Twitter15 | TR (`514098803347951616`) | missing afghan (+0.011), canada (+0.009), afghan soldiers (+0.007), 3 (+0.007), found (+0.007) | `slow_sparse` | `TR` | 0.6291 | 0.818 / 0.327 / 0.621 |
| Twitter15 | UR (`499456140044824576`) | #ferguson (+0.015), 1 (+0.006), police (+0.006), a (+0.004), tell (+0.004) | `root_only` | `UR` | 0.6608 | 0.555 / 0.481 / 0.683 |
| Twitter15 | UR (`499456140044824576`) | #ferguson (+0.015), 1 (+0.006), police (+0.006), a (+0.004), tell (+0.004) | `flat_star` | `UR` | 0.6180 | 0.521 / 0.597 / 0.589 |
| Twitter15 | UR (`499456140044824576`) | #ferguson (+0.015), 1 (+0.006), police (+0.006), a (+0.004), tell (+0.004) | `deep_viral` | `UR` | 0.8263 | 0.820 / 0.855 / 0.668 |
| Twitter15 | UR (`499456140044824576`) | #ferguson (+0.015), 1 (+0.006), police (+0.006), a (+0.004), tell (+0.004) | `slow_sparse` | `UR` | 0.8361 | 0.757 / 0.881 / 0.734 |
| Twitter16 | NR (`688752927381581824`) | @potus (+0.013), s (+0.012), iran (+0.006), of (+0.005), on (+0.005) | `root_only` | `NR` | 0.4602 | 0.716 / 0.297 / 0.340 |
| Twitter16 | NR (`688752927381581824`) | @potus (+0.013), s (+0.012), iran (+0.006), of (+0.005), on (+0.005) | `flat_star` | `NR` | 0.8155 | 0.936 / 0.845 / 0.450 |
| Twitter16 | NR (`688752927381581824`) | @potus (+0.013), s (+0.012), iran (+0.006), of (+0.005), on (+0.005) | `deep_viral` | `UR` | 0.2026 | 0.188 / 0.097 / 0.350 |
| Twitter16 | NR (`688752927381581824`) | @potus (+0.013), s (+0.012), iran (+0.006), of (+0.005), on (+0.005) | `slow_sparse` | `UR` | 0.0796 | 0.262 / 0.005 / 0.220 |
| Twitter16 | FR (`660466342038867969`) | #opkkk (+0.011), #hoodsoff (+0.008), #opkkk #hoodsoff (+0.005), 16 (+0.005), #anonymous (+0.005) | `root_only` | `FR` | 0.7193 | 0.928 / 0.308 / 0.637 |
| Twitter16 | FR (`660466342038867969`) | #opkkk (+0.011), #hoodsoff (+0.008), #opkkk #hoodsoff (+0.005), 16 (+0.005), #anonymous (+0.005) | `flat_star` | `FR` | 0.8492 | 0.903 / 0.900 / 0.615 |
| Twitter16 | FR (`660466342038867969`) | #opkkk (+0.011), #hoodsoff (+0.008), #opkkk #hoodsoff (+0.005), 16 (+0.005), #anonymous (+0.005) | `deep_viral` | `FR` | 0.7656 | 0.747 / 0.810 / 0.623 |
| Twitter16 | FR (`660466342038867969`) | #opkkk (+0.011), #hoodsoff (+0.008), #opkkk #hoodsoff (+0.005), 16 (+0.005), #anonymous (+0.005) | `slow_sparse` | `FR` | 0.9090 | 0.893 / 0.933 / 0.716 |
| Twitter16 | TR (`544291965513134080`) | gunman (+0.015), the gunman (+0.013), a (+0.011), to (+0.007), is (+0.004) | `root_only` | `TR` | 0.7468 | 0.961 / 0.410 / 0.485 |
| Twitter16 | TR (`544291965513134080`) | gunman (+0.015), the gunman (+0.013), a (+0.011), to (+0.007), is (+0.004) | `flat_star` | `TR` | 0.8833 | 0.963 / 0.922 / 0.488 |
| Twitter16 | TR (`544291965513134080`) | gunman (+0.015), the gunman (+0.013), a (+0.011), to (+0.007), is (+0.004) | `deep_viral` | `TR` | 0.7250 | 0.831 / 0.641 / 0.582 |
| Twitter16 | TR (`544291965513134080`) | gunman (+0.015), the gunman (+0.013), a (+0.011), to (+0.007), is (+0.004) | `slow_sparse` | `TR` | 0.6027 | 0.874 / 0.258 / 0.501 |
| Twitter16 | UR (`757450526153900032`) | hillary (+0.016), clinton (+0.012), victoria woodhull (+0.010), woodhull (+0.010), victoria (+0.010) | `root_only` | `UR` | 0.8818 | 0.972 / 0.669 / 0.835 |
| Twitter16 | UR (`757450526153900032`) | hillary (+0.016), clinton (+0.012), victoria woodhull (+0.010), woodhull (+0.010), victoria (+0.010) | `flat_star` | `UR` | 0.9838 | 0.993 / 0.997 / 0.770 |
| Twitter16 | UR (`757450526153900032`) | hillary (+0.016), clinton (+0.012), victoria woodhull (+0.010), woodhull (+0.010), victoria (+0.010) | `deep_viral` | `UR` | 0.9436 | 0.928 / 0.989 / 0.758 |
| Twitter16 | UR (`757450526153900032`) | hillary (+0.016), clinton (+0.012), victoria woodhull (+0.010), woodhull (+0.010), victoria (+0.010) | `slow_sparse` | `UR` | 0.9763 | 0.978 / 0.990 / 0.840 |
