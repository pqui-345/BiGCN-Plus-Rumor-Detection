# External Benchmark Positioning on Twitter15 & Twitter16

Separation into **Group A** (open `rumdetect2017` source-tweet text + structure only, identical constraint to ours) and **Group B** (full reply-tweet texts crawled via legacy Twitter API, external KGs, or user follow graphs).

## Verified Literature Results (from Surveyed PDFs)

| Data Regime | Method & Source | Twitter15 Acc | Twitter16 Acc | Protocol |
| :--- | :--- | :---: | :---: | :--- |
| Group B (Full replies + Heterogeneous Graph) | MLI-GRA (Sci. Rep. 2025) | 0.92000 | 0.92900 | 70/15/15 split |
| Group B (Full replies + BERT + GAE) | GARD (WWW 2024) | 0.91100 | 0.93200 | 5-Fold CV |
| Group B (GloVe + User Follow/Reply Net) | PESTO (WASSA 2023) | 0.91500 | 0.90800 | 5-Fold CV |
| Group B (Full replies + BERT + BiGCN) | ICP-BGCN (Appl. Sci. 2025) | 0.89700 | 0.91700 | 5-Fold CV |
| Group B (Full replies + Bayesian Edge) | EBGCN (ACL 2021, orig.) | 0.89200 | 0.91500 | 5-Fold (re-impl 2025: 85.1/85.8) |
| Group B (Full replies TF-IDF + Trans-GCN) | TRGCN (Nature HSSC 2026) | 0.89400 | 0.90100 | Early stop on Val |
| Group B (Wikidata/Probase + Attn-GCN) | KAGN (J. Big Data 2023) | 0.89230 | 0.90130 | 5-Fold CV |
| Group B (RL Key Graph + BERT) | KPG (WWW 2025) | 0.89300 | 0.88900 | 5-Fold CV |
| Group B (Tree Transformer + Pretrain) | P2T3 (2026) | 0.87400 | 0.91100 | 10 random splits |
| Group B (Full replies + RoBERTa + InfoNCE) | RAGCL (AAAI 2024) | 0.86700 | 0.90500 | 10 random splits |
| Group B (Full replies TF-IDF) | Bi-GCN Orig. (AAAI 2020) | 0.88600 | 0.88000 | 5-Fold CV |
| Group B (Global Struct + Publisher Cred.) | GS-PC (2025) | 0.84700 | 0.88600 | 30 runs + Wilcoxon |
| Group A (Open rumdetect2017, source-only) | BiGCN Re-impl (RAGCL AAAI 2024) | 0.84400 | 0.88000 | 10 random splits |
| Group A (Open rumdetect2017, source-only) | BiGCN Re-impl (BiTGN EMNLP 2023) | 0.84020 | 0.87330 | 5-Fold CV |
| Group A (Open rumdetect2017, source TF-IDF) | BiGCN (TF-IDF, COLING 2025) | 0.81800 | 0.84700 | 5-Fold / Multi-split |

## Local Clean Models (Fair Group-A SOTA Comparison — Leak-Free)

| Model | Runs | Twitter15 Acc (Mean ± Std) | Twitter16 Acc (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| `TF-IDF-Ridge` | 25 | 0.82698 ± 0.01877 | 0.83349 ± 0.02451 |
| `TF-IDF-Ridge-AutoLOO` | 25 | 0.82510 ± 0.02071 | 0.83519 ± 0.02582 |
| `TF-IDF-LR` | 25 | 0.82067 ± 0.01682 | 0.82785 ± 0.03024 |
| `TF-IDF-SVC` | 25 | 0.82430 ± 0.01959 | 0.83568 ± 0.02791 |
| `MLP-BoW` | 25 | 0.80765 ± 0.01749 | 0.82959 ± 0.02356 |
| `GCN-Single` | 25 | 0.74215 ± 0.02951 | 0.67068 ± 0.04357 |
| `GraphSAGE-Single` | 25 | 0.82322 ± 0.02265 | 0.84524 ± 0.02779 |
| `GAT-Single` | 25 | 0.80510 ± 0.02455 | 0.83522 ± 0.02264 |
| `BiGCN-Base` | 25 | 0.83221 ± 0.01980 | 0.85210 ± 0.02365 |
| `BiGCN-NoRoot` | 25 | 0.82067 ± 0.02260 | 0.85381 ± 0.02590 |
| `BiGCN-NoDropEdge` | 25 | 0.82980 ± 0.02063 | 0.85284 ± 0.02637 |
| `BiGCN-TDOnly` | 25 | 0.82336 ± 0.01830 | 0.84452 ± 0.02758 |
| `BiGCN-BUOnly` | 25 | 0.79409 ± 0.03286 | 0.73643 ± 0.05071 |
| `BiGCN-Base+` | 25 | 0.81463 ± 0.01989 | 0.85110 ± 0.01833 |
| `EBGCN` | 25 | 0.83517 ± 0.02153 | 0.85040 ± 0.02818 |
| `RAGCL` | 25 | 0.83128 ± 0.02184 | 0.84844 ± 0.02400 |
| `BiGCN-Base-AutoLOO` | 25 | 0.85651 ± 0.01937 | 0.86676 ± 0.02267 |
| `EBGCN-AutoLOO` | 25 | 0.85651 ± 0.01882 | 0.86627 ± 0.02638 |
| `RAGCL-AutoLOO` | 25 | 0.85195 ± 0.01976 | 0.86579 ± 0.02316 |
| `BiGCN-Plus-B1Only` | 25 | 0.83409 ± 0.02160 | 0.85406 ± 0.02598 |
| `BiGCN-Plus-B2Only` | 25 | 0.83181 ± 0.01908 | 0.85063 ± 0.02889 |
| `BiGCN-Plus-B12` | 25 | 0.83745 ± 0.02040 | 0.85552 ± 0.02712 |
| `BiGCN-Plus-Clean-NoGraph` | 25 | 0.84765 ± 0.01597 | 0.86138 ± 0.02659 |
| `BiGCN-Plus-Clean` | 25 | 0.85181 ± 0.01775 | 0.86408 ± 0.02418 |

> **Ghi chú loại trừ rò rỉ (Group-Leakage Exclusion):** `BiGCN-Plus-UserID` đã được loại bỏ hoàn toàn khỏi bảng đối sánh SOTA ở trên do sử dụng định danh tài khoản thô (User-ID overlap giữa các fold); xem chi tiết phân tích cảnh báo tại `user_id_leakage_diagnostic.md`.
