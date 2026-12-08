# Master Multi-Seed Summary Table

| Dataset | Model | Role | Eval | Runs | Device | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | Seed-Std (Acc) | Kappa | MCC | AUC-ROC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Twitter15 | `TF-IDF-Ridge` | Clean | last | 25 | cuda | 0.82698 ± 0.01877 | 0.82771 ± 0.01859 | 0.01059 | 0.76930 | 0.76994 | 0.95280 |
| Twitter15 | `TF-IDF-Ridge-AutoLOO` | Clean | last | 25 | cuda | 0.82510 ± 0.02071 | 0.82599 ± 0.02031 | 0.00954 | 0.76679 | 0.76760 | 0.95249 |
| Twitter15 | `TF-IDF-LR` | Clean | last | 25 | cuda | 0.82067 ± 0.01682 | 0.82254 ± 0.01633 | 0.00653 | 0.76087 | 0.76260 | 0.95188 |
| Twitter15 | `TF-IDF-SVC` | Clean | last | 25 | cuda | 0.82430 ± 0.01959 | 0.82549 ± 0.01896 | 0.01077 | 0.76571 | 0.76665 | 0.95248 |
| Twitter15 | `MLP-BoW` | Clean | last | 25 | cuda | 0.80765 ± 0.01749 | 0.80769 ± 0.01761 | 0.00923 | 0.74353 | 0.74455 | 0.95284 |
| Twitter15 | `GCN-Single` | Clean | last | 25 | cuda | 0.74215 ± 0.02951 | 0.74240 ± 0.02902 | 0.00450 | 0.65621 | 0.65828 | 0.91450 |
| Twitter15 | `GraphSAGE-Single` | Clean | last | 25 | cuda | 0.82322 ± 0.02265 | 0.82363 ± 0.02236 | 0.00386 | 0.76428 | 0.76511 | 0.95888 |
| Twitter15 | `GAT-Single` | Clean | last | 25 | cuda | 0.80510 ± 0.02455 | 0.80567 ± 0.02408 | 0.00935 | 0.74012 | 0.74155 | 0.95037 |
| Twitter15 | `BiGCN-Base` | Clean | last | 25 | cuda | 0.83221 ± 0.01980 | 0.83233 ± 0.01969 | 0.00652 | 0.77628 | 0.77747 | 0.96117 |
| Twitter15 | `BiGCN-NoRoot` | Clean | last | 25 | cuda | 0.82067 ± 0.02260 | 0.82132 ± 0.02220 | 0.00369 | 0.76087 | 0.76285 | 0.95574 |
| Twitter15 | `BiGCN-NoDropEdge` | Clean | last | 25 | cuda | 0.82980 ± 0.02063 | 0.82991 ± 0.02040 | 0.00570 | 0.77306 | 0.77419 | 0.96115 |
| Twitter15 | `BiGCN-TDOnly` | Clean | last | 25 | cuda | 0.82336 ± 0.01830 | 0.82381 ± 0.01786 | 0.00690 | 0.76446 | 0.76588 | 0.96003 |
| Twitter15 | `BiGCN-BUOnly` | Clean | last | 25 | cuda | 0.79409 ± 0.03286 | 0.79462 ± 0.03192 | 0.00884 | 0.72541 | 0.73378 | 0.94402 |
| Twitter15 | `BiGCN-Base+` | Clean | snapshot5 | 25 | cuda | 0.81463 ± 0.01989 | 0.81487 ± 0.01998 | 0.00517 | 0.75282 | 0.75479 | 0.95265 |
| Twitter15 | `EBGCN` | Clean | last | 25 | cuda | 0.83517 ± 0.02153 | 0.83527 ± 0.02119 | 0.00711 | 0.78021 | 0.78126 | 0.96153 |
| Twitter15 | `RAGCL` | Clean | last | 25 | cuda | 0.83128 ± 0.02184 | 0.83146 ± 0.02160 | 0.00466 | 0.77502 | 0.77614 | 0.96034 |
| Twitter15 | `BiGCN-Base-AutoLOO` | Clean | snapshot5 | 25 | cuda | 0.85651 ± 0.01937 | 0.85659 ± 0.01921 | 0.00790 | 0.80867 | 0.80976 | 0.96973 |
| Twitter15 | `EBGCN-AutoLOO` | Clean | snapshot5 | 25 | cuda | 0.85651 ± 0.01882 | 0.85655 ± 0.01851 | 0.00657 | 0.80867 | 0.80974 | 0.96950 |
| Twitter15 | `RAGCL-AutoLOO` | Clean | snapshot5 | 25 | cuda | 0.85195 ± 0.01976 | 0.85200 ± 0.01971 | 0.00628 | 0.80258 | 0.80365 | 0.96890 |
| Twitter15 | `BiGCN-Plus-B1Only` | Clean | snapshot5 | 25 | cuda | 0.83409 ± 0.02160 | 0.83407 ± 0.02142 | 0.00549 | 0.77879 | 0.78004 | 0.96127 |
| Twitter15 | `BiGCN-Plus-B2Only` | Clean | snapshot5 | 25 | cuda | 0.83181 ± 0.01908 | 0.83199 ± 0.01896 | 0.00831 | 0.77574 | 0.77668 | 0.96357 |
| Twitter15 | `BiGCN-Plus-B12` | Clean | snapshot5 | 25 | cuda | 0.83745 ± 0.02040 | 0.83756 ± 0.02017 | 0.00989 | 0.78326 | 0.78429 | 0.96339 |
| Twitter15 | `BiGCN-Plus-Clean-NoGraph` | Clean | snapshot5 | 25 | cuda | 0.84765 ± 0.01597 | 0.84778 ± 0.01571 | 0.00771 | 0.79686 | 0.79789 | 0.96773 |
| Twitter15 | `BiGCN-Plus-Clean` | Clean | snapshot5 | 25 | cuda | 0.85181 ± 0.01775 | 0.85196 ± 0.01754 | 0.00860 | 0.80241 | 0.80341 | 0.96894 |
| Twitter15 | `BiGCN-Plus-UserID` | Diagnostic (User-ID Leakage — Excluded from SOTA) | snapshot5 | 25 | cuda | 0.88054 ± 0.02150 | 0.88035 ± 0.02145 | 0.00952 | 0.84071 | 0.84146 | 0.98014 |
| Twitter16 | `TF-IDF-Ridge` | Clean | last | 25 | cuda | 0.83349 ± 0.02451 | 0.83411 ± 0.02416 | 0.00444 | 0.77798 | 0.77902 | 0.95814 |
| Twitter16 | `TF-IDF-Ridge-AutoLOO` | Clean | last | 25 | cuda | 0.83519 ± 0.02582 | 0.83586 ± 0.02526 | 0.00432 | 0.78025 | 0.78135 | 0.95797 |
| Twitter16 | `TF-IDF-LR` | Clean | last | 25 | cuda | 0.82785 ± 0.03024 | 0.82961 ± 0.02978 | 0.00629 | 0.77045 | 0.77310 | 0.95868 |
| Twitter16 | `TF-IDF-SVC` | Clean | last | 25 | cuda | 0.83568 ± 0.02791 | 0.83655 ± 0.02730 | 0.00947 | 0.78090 | 0.78247 | 0.95799 |
| Twitter16 | `MLP-BoW` | Clean | last | 25 | cuda | 0.82959 ± 0.02356 | 0.82933 ± 0.02388 | 0.00908 | 0.77277 | 0.77387 | 0.96339 |
| Twitter16 | `GCN-Single` | Clean | last | 25 | cuda | 0.67068 ± 0.04357 | 0.66658 ± 0.04500 | 0.02024 | 0.56078 | 0.56446 | 0.88297 |
| Twitter16 | `GraphSAGE-Single` | Clean | last | 25 | cuda | 0.84524 ± 0.02779 | 0.84527 ± 0.02810 | 0.00356 | 0.79364 | 0.79469 | 0.96753 |
| Twitter16 | `GAT-Single` | Clean | last | 25 | cuda | 0.83522 ± 0.02264 | 0.83666 ± 0.02243 | 0.00545 | 0.78027 | 0.78297 | 0.95991 |
| Twitter16 | `BiGCN-Base` | Clean | last | 25 | cuda | 0.85210 ± 0.02365 | 0.85296 ± 0.02377 | 0.00269 | 0.80277 | 0.80457 | 0.96839 |
| Twitter16 | `BiGCN-NoRoot` | Clean | last | 25 | cuda | 0.85381 ± 0.02590 | 0.85533 ± 0.02572 | 0.00580 | 0.80505 | 0.80772 | 0.96460 |
| Twitter16 | `BiGCN-NoDropEdge` | Clean | last | 25 | cuda | 0.85284 ± 0.02637 | 0.85339 ± 0.02653 | 0.00482 | 0.80376 | 0.80501 | 0.96845 |
| Twitter16 | `BiGCN-TDOnly` | Clean | last | 25 | cuda | 0.84452 ± 0.02758 | 0.84532 ± 0.02759 | 0.00484 | 0.79269 | 0.79392 | 0.96486 |
| Twitter16 | `BiGCN-BUOnly` | Clean | last | 25 | cuda | 0.73643 ± 0.05071 | 0.73670 ± 0.05137 | 0.01510 | 0.64845 | 0.66159 | 0.91514 |
| Twitter16 | `BiGCN-Base+` | Clean | snapshot5 | 25 | cuda | 0.85110 ± 0.01833 | 0.85177 ± 0.01839 | 0.00531 | 0.80147 | 0.80357 | 0.96696 |
| Twitter16 | `EBGCN` | Clean | last | 25 | cuda | 0.85040 ± 0.02818 | 0.85110 ± 0.02839 | 0.00864 | 0.80050 | 0.80192 | 0.96848 |
| Twitter16 | `RAGCL` | Clean | last | 25 | cuda | 0.84844 ± 0.02400 | 0.84888 ± 0.02415 | 0.00346 | 0.79790 | 0.79910 | 0.96703 |
| Twitter16 | `BiGCN-Base-AutoLOO` | Clean | snapshot5 | 25 | cuda | 0.86676 ± 0.02267 | 0.86725 ± 0.02284 | 0.00537 | 0.82233 | 0.82359 | 0.97359 |
| Twitter16 | `EBGCN-AutoLOO` | Clean | snapshot5 | 25 | cuda | 0.86627 ± 0.02638 | 0.86684 ± 0.02657 | 0.00546 | 0.82168 | 0.82293 | 0.97388 |
| Twitter16 | `RAGCL-AutoLOO` | Clean | snapshot5 | 25 | cuda | 0.86579 ± 0.02316 | 0.86618 ± 0.02337 | 0.00178 | 0.82104 | 0.82205 | 0.97330 |
| Twitter16 | `BiGCN-Plus-B1Only` | Clean | snapshot5 | 25 | cuda | 0.85406 ± 0.02598 | 0.85466 ± 0.02589 | 0.00473 | 0.80539 | 0.80677 | 0.96801 |
| Twitter16 | `BiGCN-Plus-B2Only` | Clean | snapshot5 | 25 | cuda | 0.85063 ± 0.02889 | 0.85086 ± 0.02907 | 0.00522 | 0.80083 | 0.80182 | 0.97037 |
| Twitter16 | `BiGCN-Plus-B12` | Clean | snapshot5 | 25 | cuda | 0.85552 ± 0.02712 | 0.85616 ± 0.02726 | 0.00725 | 0.80734 | 0.80854 | 0.97040 |
| Twitter16 | `BiGCN-Plus-Clean-NoGraph` | Clean | snapshot5 | 25 | cuda | 0.86138 ± 0.02659 | 0.86195 ± 0.02677 | 0.00487 | 0.81516 | 0.81632 | 0.97294 |
| Twitter16 | `BiGCN-Plus-Clean` | Clean | snapshot5 | 25 | cuda | 0.86408 ± 0.02418 | 0.86460 ± 0.02456 | 0.00596 | 0.81875 | 0.82004 | 0.97383 |
| Twitter16 | `BiGCN-Plus-UserID` | Diagnostic (User-ID Leakage — Excluded from SOTA) | snapshot5 | 25 | cuda | 0.88558 ± 0.02283 | 0.88568 ± 0.02295 | 0.00630 | 0.84743 | 0.84834 | 0.98221 |
