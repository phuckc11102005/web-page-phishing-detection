# Tổng Hợp Kết Quả Mục 2.4(c) – Chuyển Đổi Sang Bài Toán Hồi Quy Trên Hàm Quyết Định SVM RBF

- Mô hình nguồn sinh nhãn liên tục $y_{score} = f_{SVM}(x)$: **`SVM RBF (C=10, gamma=scale)`** (huấn luyện độc lập trên tập `train` của từng tỷ lệ chia, Zero Data Leakage).
- Số chiều sau giảm PCA ~1/3: **`27`** chiều (từ 81 đặc trưng chuẩn hóa).
- Siêu tham số tối ưu chọn từ khảo sát trên `split_4_1`: **`Ridge (alpha=100)`** và **`K-NN Regressor (k=5, weights='distance')`**.

## 1. Thống Kê Biến Mục Tiêu Liên Tục $y_{score} = \text{decision\_function}(X)$ Qua 03 Tỷ Lệ Chia

| split_name | n_train | n_test | n_support_vectors | source_svm_val_f1 | source_svm_val_roc_auc | train_score_mean | train_score_std | test_score_mean | test_score_std | test_score_min | test_score_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| split_4_1 | 9143 | 2286 | 1549 | 0.9632 | 0.9895 | -0.1714 | 2.1815 | -0.1565 | 2.1638 | -5.4765 | 4.9643 |
| split_7_3 | 8000 | 3429 | 1410 | 0.962 | 0.9892 | -0.1965 | 2.1883 | -0.1814 | 2.1863 | -5.5606 | 4.9062 |
| split_6_4 | 6857 | 4572 | 1288 | 0.9594 | 0.9891 | -0.1836 | 2.1287 | -0.1836 | 2.1317 | -5.3824 | 4.9614 |

## 2. Kết Quả Hồi Quy Đầy Đủ Qua 03 Tỷ Lệ Chia (`4:1`, `7:3`, `6:4`) × 02 Không Gian (Full 81D vs. PCA 1/3)

| split_name | feature_space | n_features | model | train_rmse | train_r2 | test_mae | test_mse | test_rmse | test_r2 | overfit_gap_r2 | sign_agreement_svm_pct | implied_cls_f1 | infer_us_per_url |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| split_4_1 | Full_Raw_Scaled | 81 | Ridge Regression (alpha=100) | 0.8534 | 0.847 | 0.6826 | 0.8005 | 0.8947 | 0.829 | 0.018 | 93.09 | 0.9163 | 0.11 |
| split_4_1 | Full_Raw_Scaled | 81 | K-NN Regressor (k=5, distance) | 0.0 | 1.0 | 0.4617 | 0.4517 | 0.6721 | 0.9035 | 0.0965 | 95.54 | 0.9419 | 20.77 |
| split_4_1 | PCA_1_3_Dim | 27 | Ridge Regression (alpha=100) | 1.1428 | 0.7256 | 0.8888 | 1.3277 | 1.1523 | 0.7164 | 0.0092 | 91.78 | 0.901 | 0.08 |
| split_4_1 | PCA_1_3_Dim | 27 | K-NN Regressor (k=5, distance) | 0.0 | 1.0 | 0.4554 | 0.4391 | 0.6627 | 0.9062 | 0.0938 | 95.84 | 0.9407 | 14.06 |
| split_7_3 | Full_Raw_Scaled | 81 | Ridge Regression (alpha=100) | 0.8613 | 0.8451 | 0.6679 | 0.7678 | 0.8762 | 0.8394 | 0.0057 | 93.5 | 0.9227 | 0.13 |
| split_7_3 | Full_Raw_Scaled | 81 | K-NN Regressor (k=5, distance) | 0.0 | 1.0 | 0.4696 | 0.4687 | 0.6846 | 0.9019 | 0.0981 | 95.77 | 0.9437 | 18.0 |
| split_7_3 | PCA_1_3_Dim | 27 | Ridge Regression (alpha=100) | 1.171 | 0.7137 | 0.897 | 1.3444 | 1.1595 | 0.7187 | -0.0051 | 91.69 | 0.8984 | 0.05 |
| split_7_3 | PCA_1_3_Dim | 27 | K-NN Regressor (k=5, distance) | 0.0 | 1.0 | 0.47 | 0.4641 | 0.6812 | 0.9029 | 0.0971 | 96.09 | 0.9418 | 11.36 |
| split_6_4 | Full_Raw_Scaled | 81 | Ridge Regression (alpha=100) | 0.835 | 0.8461 | 0.644 | 0.7061 | 0.8403 | 0.8446 | 0.0015 | 93.68 | 0.9228 | 0.09 |
| split_6_4 | Full_Raw_Scaled | 81 | K-NN Regressor (k=5, distance) | 0.0 | 1.0 | 0.463 | 0.4509 | 0.6715 | 0.9008 | 0.0992 | 95.01 | 0.9377 | 16.95 |
| split_6_4 | PCA_1_3_Dim | 27 | Ridge Regression (alpha=100) | 1.1347 | 0.7159 | 0.8568 | 1.229 | 1.1086 | 0.7296 | -0.0137 | 91.73 | 0.9007 | 0.04 |
| split_6_4 | PCA_1_3_Dim | 27 | K-NN Regressor (k=5, distance) | 0.0 | 1.0 | 0.4728 | 0.4666 | 0.6831 | 0.8973 | 0.1027 | 95.12 | 0.9336 | 10.89 |

## 3. So Sánh Trực Tiếp Tác Động Của Giảm Chiều Còn 1/3 (PCA 27D − Full 81D, Kịch Bản 4:1)

| model | full_rmse | pca_1_3_rmse | delta_rmse_pca_minus_full | full_r2 | pca_1_3_r2 | delta_r2_pca_minus_full | full_infer_us | pca_1_3_infer_us |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ridge Regression (alpha=100) | 0.8947 | 1.1523 | 0.2576 | 0.829 | 0.7164 | -0.1126 | 0.11 | 0.08 |
| K-NN Regressor (k=5, distance) | 0.6721 | 0.6627 | -0.0094 | 0.9035 | 0.9062 | 0.0027 | 20.77 | 14.06 |

