# Tổng Hợp Kết Quả Phân Loại Nhóm 1 – Gaussian Naïve Bayes & Decision Tree (Mục 2.4a, 2.4b)

- `var_smoothing` tối ưu cho GaussianNB (theo Val F1 trên `split_4_1`): **1e-02**.

## 1. So Sánh Các Không Gian Đặc Trưng Trên Kịch Bản Chuẩn 4:1 (80% – 20%)

| feature_space | n_features | model | train_f1 | val_f1 | overfit_gap_f1 | val_accuracy | val_recall | val_fpr | val_roc_auc | infer_us_per_url |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full_Raw_Scaled | 81 | GaussianNB (Default, vs=1e-9) | 0.5583 | 0.5685 | -0.0101 | 0.6912 | 0.4068 | 0.0245 | 0.9264 | 1.52 |
| Full_Raw_Scaled | 81 | GaussianNB (Tuned, vs=1e-02) | 0.66 | 0.6715 | -0.0115 | 0.7428 | 0.5258 | 0.0402 | 0.926 | 1.76 |
| Full_Raw_Scaled | 81 | DecisionTree (Unpruned) | 1.0 | 0.9346 | 0.0654 | 0.9348 | 0.9309 | 0.0612 | 0.9348 | 0.27 |
| Full_Raw_Scaled | 81 | DecisionTree (Pruned) | 0.9432 | 0.9285 | 0.0147 | 0.9287 | 0.9256 | 0.0682 | 0.9665 | 0.2 |
| URL_Only_Scaled | 55 | GaussianNB (Default, vs=1e-9) | 0.5223 | 0.5248 | -0.0025 | 0.6689 | 0.3657 | 0.028 | 0.8668 | 1.42 |
| URL_Only_Scaled | 55 | GaussianNB (Tuned, vs=1e-02) | 0.6315 | 0.6357 | -0.0042 | 0.7222 | 0.4847 | 0.0402 | 0.8666 | 0.95 |
| URL_Only_Scaled | 55 | DecisionTree (Unpruned) | 0.997 | 0.8752 | 0.1218 | 0.8758 | 0.8714 | 0.1199 | 0.8752 | 0.27 |
| URL_Only_Scaled | 55 | DecisionTree (Pruned) | 0.8785 | 0.871 | 0.0076 | 0.8683 | 0.8889 | 0.1522 | 0.9293 | 0.22 |
| PCA_90pct | 52 | GaussianNB (Default, vs=1e-9) | 0.626 | 0.6361 | -0.0101 | 0.7122 | 0.5031 | 0.0787 | 0.8725 | 0.61 |
| PCA_90pct | 52 | GaussianNB (Tuned, vs=1e-02) | 0.6027 | 0.6134 | -0.0106 | 0.7038 | 0.4698 | 0.0621 | 0.879 | 0.41 |
| PCA_90pct | 52 | DecisionTree (Unpruned) | 1.0 | 0.8873 | 0.1127 | 0.8876 | 0.8854 | 0.1102 | 0.8876 | 0.22 |
| PCA_90pct | 52 | DecisionTree (Pruned) | 0.9238 | 0.8935 | 0.0304 | 0.8937 | 0.8915 | 0.1041 | 0.9407 | 0.2 |
| FactorAnalysis_1_3 | 27 | GaussianNB (Default, vs=1e-9) | 0.6554 | 0.6737 | -0.0183 | 0.7288 | 0.5599 | 0.1024 | 0.8615 | 0.29 |
| FactorAnalysis_1_3 | 27 | GaussianNB (Tuned, vs=1e-02) | 0.6517 | 0.6681 | -0.0163 | 0.7266 | 0.5503 | 0.0971 | 0.8624 | 0.64 |
| FactorAnalysis_1_3 | 27 | DecisionTree (Unpruned) | 1.0 | 0.8772 | 0.1228 | 0.8784 | 0.8688 | 0.112 | 0.8784 | 0.17 |
| FactorAnalysis_1_3 | 27 | DecisionTree (Pruned) | 0.9189 | 0.9023 | 0.0167 | 0.902 | 0.9046 | 0.1006 | 0.9352 | 0.29 |

## 2. Chẩn Đoán Overfitting & Hiệu Quả Cắt Tỉa Decision Tree (Full Features – 4:1)

| config_label | tree_depth | tree_leaves | train_accuracy | val_accuracy | train_f1 | val_f1 | overfit_gap_f1 | val_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unpruned (Overfit) | 20 | 386 | 1.0 | 0.9348 | 1.0 | 0.9346 | 0.0654 | 0.9348 |
| Pre-pruned (max_depth=10) | 10 | 208 | 0.9814 | 0.937 | 0.9814 | 0.9366 | 0.0448 | 0.929 |
| Pre-pruned (depth=10, leaf=5) | 10 | 165 | 0.9698 | 0.9388 | 0.9699 | 0.9392 | 0.0307 | 0.9551 |
| Pre + Post Pruned (depth=10, leaf=5, ccp=0.001) | 8 | 25 | 0.9433 | 0.9287 | 0.9432 | 0.9285 | 0.0147 | 0.9665 |
| Strong Pruned (depth=8, leaf=10, ccp=0.002) | 8 | 18 | 0.9371 | 0.9248 | 0.937 | 0.925 | 0.012 | 0.9622 |

## 3. Top 15 Đặc Trưng Quan Trọng Nhất (Gini Importance – Decision Tree Đã Cắt Tỉa)

| feature | group | gini_importance | importance_pct |
| --- | --- | --- | --- |
| google_index | External | 0.66993 | 66.99 |
| page_rank | External | 0.11549 | 11.55 |
| nb_hyperlinks | HTML | 0.1033 | 10.33 |
| nb_www | URL | 0.02347 | 2.35 |
| nb_qm | URL | 0.02053 | 2.05 |
| phish_hints | URL | 0.01214 | 1.21 |
| web_traffic | External | 0.01142 | 1.14 |
| length_words_raw | URL | 0.00708 | 0.71 |
| domain_age | External | 0.00697 | 0.7 |
| safe_anchor | HTML | 0.00635 | 0.64 |
| avg_word_path | URL | 0.00568 | 0.57 |
| length_hostname | URL | 0.00524 | 0.52 |
| nb_hyphens | URL | 0.00398 | 0.4 |
| shortest_word_host | URL | 0.003 | 0.3 |
| nb_dots | URL | 0.00284 | 0.28 |

## 4. Luật Cây Quyết Định Ngắn Gọn (max_depth=3, Thang Đo Gốc)

```text
|--- google_index <= 0.50
|   |--- page_rank <= 0.50
|   |   |--- avg_word_path <= 1.00
|   |   |   |--- class: legitimate(0)
|   |   |--- avg_word_path >  1.00
|   |   |   |--- class: phishing(1)
|   |--- page_rank >  0.50
|   |   |--- nb_qm <= 0.50
|   |   |   |--- class: legitimate(0)
|   |   |--- nb_qm >  0.50
|   |   |   |--- class: legitimate(0)
|--- google_index >  0.50
|   |--- page_rank <= 2.50
|   |   |--- page_rank <= 1.50
|   |   |   |--- class: phishing(1)
|   |   |--- page_rank >  1.50
|   |   |   |--- class: phishing(1)
|   |--- page_rank >  2.50
|   |   |--- nb_hyperlinks <= 36.50
|   |   |   |--- class: phishing(1)
|   |   |--- nb_hyperlinks >  36.50
|   |   |   |--- class: legitimate(0)
```
