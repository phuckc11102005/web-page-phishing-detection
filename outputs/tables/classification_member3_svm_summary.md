# Tổng Hợp Kết Quả Phân Loại Nhóm 3 – SVM Kernel RBF & Đối Chứng SVM Linear (Thành Viên 3 – Mục 2.4a, 2.4b)

- Cấu hình tối ưu trên `split_4_1` (Full 81D theo Validation F1 & ROC-AUC): **`SVM RBF (C = 10, gamma = scale)`**.

## 1. So Sánh Các Không Gian Đặc Trưng & Kernel Trên Kịch Bản Chuẩn 4:1 (80% – 20%)

| feature_space | n_features | model | train_f1 | val_f1 | overfit_gap_f1 | val_accuracy | val_precision | val_recall | val_fpr | val_roc_auc | val_pr_auc | n_support_vectors | sv_ratio_pct | fit_time_ms | infer_us_per_url |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full_Raw_Scaled | 81 | SVM (Linear, C=1) | 0.9508 | 0.935 | 0.0158 | 0.9353 | 0.9391 | 0.9309 | 0.0604 | 0.9805 | 0.9802 | 2791 | 30.53 | 103.6 | 0.13 |
| Full_Raw_Scaled | 81 | SVM (RBF, C=0.1, gamma=scale – Strong Reg) | 0.9461 | 0.9345 | 0.0116 | 0.9339 | 0.9269 | 0.9423 | 0.0744 | 0.9814 | 0.9795 | 2869 | 31.38 | 1073.74 | 190.42 |
| Full_Raw_Scaled | 81 | SVM (RBF, C=1, gamma=scale – Default) | 0.971 | 0.9525 | 0.0185 | 0.9528 | 0.9584 | 0.9466 | 0.0411 | 0.9873 | 0.9858 | 1825 | 19.96 | 649.67 | 124.52 |
| Full_Raw_Scaled | 81 | SVM (RBF, C=10, gamma=scale – Tuned) | 0.9909 | 0.9632 | 0.0277 | 0.9633 | 0.9641 | 0.9624 | 0.0359 | 0.9895 | 0.9881 | 1549 | 16.94 | 724.64 | 98.14 |
| Full_Raw_Scaled | 81 | SVM (RBF, C=100, gamma=0.1 – Overfit) | 1.0 | 0.9361 | 0.0639 | 0.9335 | 0.9012 | 0.9738 | 0.1067 | 0.9846 | 0.9832 | 5375 | 58.79 | 3567.13 | 359.29 |
| URL_Only_Scaled | 55 | SVM (Linear, C=1) | 0.8469 | 0.8437 | 0.0032 | 0.8491 | 0.875 | 0.8145 | 0.1164 | 0.9369 | 0.9389 | 6119 | 66.93 | 100.87 | 0.14 |
| URL_Only_Scaled | 55 | SVM (RBF, C=0.1, gamma=scale – Strong Reg) | 0.8638 | 0.8643 | -0.0005 | 0.86 | 0.8387 | 0.8915 | 0.1715 | 0.9411 | 0.9433 | 4437 | 48.53 | 1411.6 | 271.33 |
| URL_Only_Scaled | 55 | SVM (RBF, C=1, gamma=scale – Default) | 0.9014 | 0.894 | 0.0074 | 0.8941 | 0.8948 | 0.8933 | 0.105 | 0.9585 | 0.9574 | 3327 | 36.39 | 1074.48 | 198.3 |
| URL_Only_Scaled | 55 | SVM (RBF, C=10, gamma=scale – Tuned) | 0.9337 | 0.904 | 0.0298 | 0.9042 | 0.906 | 0.902 | 0.0936 | 0.9664 | 0.9669 | 2648 | 28.96 | 1110.69 | 164.93 |
| URL_Only_Scaled | 55 | SVM (RBF, C=100, gamma=0.1 – Overfit) | 0.9871 | 0.8956 | 0.0914 | 0.8946 | 0.8868 | 0.9046 | 0.1155 | 0.939 | 0.9293 | 3453 | 37.77 | 2573.06 | 216.01 |
| PCA_90pct | 52 | SVM (Linear, C=1) | 0.9464 | 0.9327 | 0.0137 | 0.9326 | 0.9319 | 0.9335 | 0.0682 | 0.9781 | 0.9766 | 3002 | 32.83 | 53.94 | 0.12 |
| PCA_90pct | 52 | SVM (RBF, C=0.1, gamma=scale – Strong Reg) | 0.9423 | 0.935 | 0.0073 | 0.9344 | 0.9269 | 0.9431 | 0.0744 | 0.9791 | 0.9755 | 2819 | 30.83 | 799.5 | 170.61 |
| PCA_90pct | 52 | SVM (RBF, C=1, gamma=scale – Default) | 0.9644 | 0.9465 | 0.0179 | 0.9466 | 0.9482 | 0.9449 | 0.0516 | 0.9844 | 0.981 | 1820 | 19.91 | 507.43 | 105.66 |
| PCA_90pct | 52 | SVM (RBF, C=10, gamma=scale – Tuned) | 0.982 | 0.9552 | 0.0268 | 0.9554 | 0.9586 | 0.9519 | 0.0411 | 0.9876 | 0.9843 | 1545 | 16.9 | 580.59 | 90.67 |
| PCA_90pct | 52 | SVM (RBF, C=100, gamma=0.1 – Overfit) | 1.0 | 0.9388 | 0.0612 | 0.937 | 0.9132 | 0.9659 | 0.0919 | 0.9846 | 0.9814 | 4558 | 49.85 | 1642.2 | 276.9 |
| FactorAnalysis_1_3 | 27 | SVM (Linear, C=1) | 0.9348 | 0.9216 | 0.0132 | 0.9217 | 0.9228 | 0.9204 | 0.077 | 0.9725 | 0.9704 | 3521 | 38.51 | 16.58 | 0.1 |
| FactorAnalysis_1_3 | 27 | SVM (RBF, C=0.1, gamma=scale – Strong Reg) | 0.9419 | 0.9384 | 0.0035 | 0.9379 | 0.9311 | 0.9458 | 0.07 | 0.9793 | 0.9744 | 2902 | 31.74 | 741.28 | 168.74 |
| FactorAnalysis_1_3 | 27 | SVM (RBF, C=1, gamma=scale – Default) | 0.9639 | 0.9463 | 0.0176 | 0.9462 | 0.9443 | 0.9484 | 0.056 | 0.9831 | 0.9791 | 1852 | 20.26 | 510.87 | 108.99 |
| FactorAnalysis_1_3 | 27 | SVM (RBF, C=10, gamma=scale – Tuned) | 0.9794 | 0.9506 | 0.0289 | 0.9506 | 0.9502 | 0.951 | 0.0499 | 0.9849 | 0.9813 | 1497 | 16.37 | 513.11 | 88.15 |
| FactorAnalysis_1_3 | 27 | SVM (RBF, C=100, gamma=0.1 – Overfit) | 0.9989 | 0.9424 | 0.0565 | 0.9423 | 0.9407 | 0.944 | 0.0595 | 0.9792 | 0.9737 | 1946 | 21.28 | 911.37 | 113.16 |

## 2. Khảo Sát Regularization & Overfitting Theo Lưới (C, gamma) – Full 81D (4:1)

| gamma_param | C | train_accuracy | val_accuracy | train_f1 | val_f1 | overfit_gap_f1 | val_roc_auc | n_support_vectors | sv_ratio_pct | fit_time_ms | infer_us_per_url | diagnosis_regime |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 0.1 | 0.9454 | 0.9318 | 0.9458 | 0.9322 | 0.0136 | 0.9812 | 2850 | 31.17 | 1155.95 | 211.55 | Underfit (Chưa khớp) |
| 0.01 | 1.0 | 0.9684 | 0.9497 | 0.9683 | 0.9495 | 0.0187 | 0.987 | 1753 | 19.17 | 735.88 | 119.8 | Balanced (Ổn định) |
| 0.01 | 10.0 | 0.9879 | 0.9619 | 0.9878 | 0.9618 | 0.026 | 0.9895 | 1452 | 15.88 | 754.29 | 102.28 | Mild Overfit (Chớm quá khớp) |
| 0.01 | 100.0 | 0.9986 | 0.9563 | 0.9986 | 0.9563 | 0.0423 | 0.9868 | 1365 | 14.93 | 942.28 | 102.11 | Overfit (Quá khớp) |
| scale | 0.1 | 0.9456 | 0.9339 | 0.9461 | 0.9345 | 0.0116 | 0.9814 | 2869 | 31.38 | 1198.68 | 194.96 | Underfit (Chưa khớp) |
| scale | 1.0 | 0.9711 | 0.9528 | 0.971 | 0.9525 | 0.0185 | 0.9873 | 1825 | 19.96 | 831.56 | 116.77 | Balanced (Ổn định) |
| scale | 10.0 | 0.9909 | 0.9633 | 0.9909 | 0.9632 | 0.0277 | 0.9895 | 1549 | 16.94 | 693.23 | 105.99 | Optimal (Tối ưu) |
| scale | 100.0 | 0.9995 | 0.9567 | 0.9995 | 0.9568 | 0.0427 | 0.9856 | 1475 | 16.13 | 844.5 | 93.6 | Overfit (Quá khớp) |
| 0.1 | 0.1 | 0.8379 | 0.8158 | 0.8587 | 0.8412 | 0.0175 | 0.9702 | 6807 | 74.45 | 2544.96 | 464.21 | Underfit (Chưa khớp) |
| 0.1 | 1.0 | 0.9961 | 0.9304 | 0.9961 | 0.9332 | 0.0629 | 0.9847 | 5325 | 58.24 | 2923.02 | 368.14 | Overfit (Quá khớp) |
| 0.1 | 10.0 | 1.0 | 0.9335 | 1.0 | 0.9361 | 0.0639 | 0.9846 | 5375 | 58.79 | 3552.16 | 360.66 | Overfit (Quá khớp) |
| 0.1 | 100.0 | 1.0 | 0.9335 | 1.0 | 0.9361 | 0.0639 | 0.9846 | 5375 | 58.79 | 3650.16 | 355.45 | Overfit (Quá khớp) |

## 3. Độ Ổn Định Qua 03 Tỷ Lệ Chia Phân Tầng (4:1, 7:3, 6:4 – Full vs. URL-Only)

| split_name | feature_space | model | train_f1 | val_f1 | overfit_gap_f1 | val_accuracy | val_recall | val_fpr | val_roc_auc | n_support_vectors | infer_us_per_url |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| split_4_1 | Full_Raw_Scaled | SVM (Linear, C=1) | 0.9508 | 0.935 | 0.0158 | 0.9353 | 0.9309 | 0.0604 | 0.9805 | 2791 | 0.13 |
| split_4_1 | Full_Raw_Scaled | SVM (RBF, C=10, gamma=scale – Tuned) | 0.9909 | 0.9632 | 0.0277 | 0.9633 | 0.9624 | 0.0359 | 0.9895 | 1549 | 98.14 |
| split_4_1 | URL_Only_Scaled | SVM (Linear, C=1) | 0.8469 | 0.8437 | 0.0032 | 0.8491 | 0.8145 | 0.1164 | 0.9369 | 6119 | 0.14 |
| split_4_1 | URL_Only_Scaled | SVM (RBF, C=10, gamma=scale – Tuned) | 0.9337 | 0.904 | 0.0298 | 0.9042 | 0.902 | 0.0936 | 0.9664 | 2648 | 164.93 |
| split_7_3 | Full_Raw_Scaled | SVM (Linear, C=1) | 0.9504 | 0.94 | 0.0104 | 0.9402 | 0.937 | 0.0566 | 0.9833 | 2453 | 0.12 |
| split_7_3 | Full_Raw_Scaled | SVM (RBF, C=10, gamma=scale – Tuned) | 0.992 | 0.962 | 0.03 | 0.9621 | 0.9592 | 0.035 | 0.9892 | 1410 | 92.04 |
| split_7_3 | URL_Only_Scaled | SVM (Linear, C=1) | 0.8432 | 0.8496 | -0.0064 | 0.8548 | 0.8209 | 0.1114 | 0.9415 | 5408 | 0.08 |
| split_7_3 | URL_Only_Scaled | SVM (RBF, C=10, gamma=scale – Tuned) | 0.9332 | 0.9044 | 0.0288 | 0.9046 | 0.902 | 0.0927 | 0.9676 | 2378 | 166.84 |
| split_6_4 | Full_Raw_Scaled | SVM (Linear, C=1) | 0.9488 | 0.9409 | 0.0079 | 0.9412 | 0.937 | 0.0547 | 0.9837 | 2091 | 0.11 |
| split_6_4 | Full_Raw_Scaled | SVM (RBF, C=10, gamma=scale – Tuned) | 0.992 | 0.9594 | 0.0326 | 0.9595 | 0.9563 | 0.0372 | 0.9891 | 1288 | 81.74 |
| split_6_4 | URL_Only_Scaled | SVM (Linear, C=1) | 0.8418 | 0.8494 | -0.0075 | 0.855 | 0.8176 | 0.1076 | 0.9395 | 4663 | 0.09 |
| split_6_4 | URL_Only_Scaled | SVM (RBF, C=10, gamma=scale – Tuned) | 0.9322 | 0.9046 | 0.0276 | 0.9051 | 0.9003 | 0.0901 | 0.9654 | 2100 | 123.23 |

## 4. Phân Tích Biên Quyết Định `decision_function(X)` Theo 02 Lớp Thực Tế (Validation 4:1)

| model_config | val_f1 | val_roc_auc | n_support_vectors | sv_ratio_pct | legit_score_mean | legit_score_median | legit_score_std | phish_score_mean | phish_score_median | phish_score_std | mean_margin_separation | cohen_d_separation | in_margin_all_pct | in_margin_legit_pct | in_margin_phish_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SVM RBF Tuned – Full (81D) | 0.9632 | 0.9895 | 1549 | 16.94 | -2.0481 | -2.125 | 1.1086 | 1.7351 | 1.7203 | 0.9892 | 3.7832 | 3.601 | 16.75 | 15.66 | 17.85 |
| SVM Linear (C=1) – Full (81D) | 0.935 | 0.9805 | 2791 | 30.53 | -1.4015 | -1.3857 | 0.9688 | 1.9315 | 1.5652 | 2.0083 | 3.333 | 2.1139 | 29.53 | 31.15 | 27.91 |
| SVM RBF Tuned – URL-Only (55D) | 0.904 | 0.9664 | 2648 | 28.96 | -1.3809 | -1.4897 | 0.9349 | 1.5098 | 1.4293 | 1.1759 | 2.8907 | 2.7213 | 25.46 | 23.01 | 27.91 |

## 5. Hồ Sơ Nhóm Kết Quả TN / FP / FN / TP Của SVM RBF Tối Ưu (Full 81D – 4:1)

| outcome | count | pct_of_val | mean_decision_score | median_decision_score | in_margin_pct | mean_length_url | mean_page_rank | mean_google_index | mean_nb_hyperlinks | mean_domain_age | mean_phish_hints | mean_ratio_digits_url |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TN (Legit đúng) | 1102 | 48.21 | -2.1522 | -2.1697 | 13.25 | 48.676 | 4.578 | 0.181 | 142.718 | 5324.953 | 0.037 | 0.023 |
| FP (Chặn nhầm web sạch) | 41 | 1.79 | 0.7495 | 0.6338 | 80.49 | 62.561 | 2.683 | 0.61 | 34.463 | 3201.415 | 0.244 | 0.052 |
| FN (Bỏ lọt phishing) | 43 | 1.88 | -0.7842 | -0.6795 | 65.12 | 38.047 | 2.767 | 0.256 | 90.791 | 3128.395 | 0.023 | 0.028 |
| TP (Phishing đúng) | 1100 | 48.12 | 1.8335 | 1.7531 | 16.0 | 77.297 | 1.839 | 0.916 | 30.342 | 2931.248 | 0.649 | 0.088 |

## 6. Đánh Đổi Độ Chính Xác – Số Support Vectors – Tốc Độ Suy Luận Khi Triển Khai Thực Tế

| feature_space | n_features | model | kernel | val_accuracy | val_precision | val_recall | val_f1 | val_fpr | val_roc_auc | val_pr_auc | overfit_gap_f1 | n_support_vectors | sv_ratio_pct | fit_time_ms | infer_time_ms | infer_us_per_url | throughput_urls_per_sec | deployment_context |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full_Raw_Scaled | 81 | SVM (Linear, C=1) | LINEAR | 0.9353 | 0.9391 | 0.9309 | 0.935 | 0.0604 | 0.9805 | 0.9802 | 0.0158 | 2791 | 30.53 | 103.6 | 0.291 | 0.13 | 7866483.1 | Tường lửa doanh nghiệp (Kiểm tra sâu URL + HTML + External) |
| Full_Raw_Scaled | 81 | SVM (RBF, C=10, gamma=scale – Tuned) | RBF | 0.9633 | 0.9641 | 0.9624 | 0.9632 | 0.0359 | 0.9895 | 0.9881 | 0.0277 | 1549 | 16.94 | 724.64 | 224.353 | 98.14 | 10189.3 | Tường lửa doanh nghiệp (Kiểm tra sâu URL + HTML + External) |
| URL_Only_Scaled | 55 | SVM (Linear, C=1) | LINEAR | 0.8491 | 0.875 | 0.8145 | 0.8437 | 0.1164 | 0.9369 | 0.9389 | 0.0032 | 6119 | 66.93 | 100.87 | 0.329 | 0.14 | 6950442.1 | Phát hiện sớm ở tầng mạng/trình duyệt (Chỉ phân tích chuỗi URL) |
| URL_Only_Scaled | 55 | SVM (RBF, C=10, gamma=scale – Tuned) | RBF | 0.9042 | 0.906 | 0.902 | 0.904 | 0.0936 | 0.9664 | 0.9669 | 0.0298 | 2648 | 28.96 | 1110.69 | 377.034 | 164.93 | 6063.1 | Phát hiện sớm ở tầng mạng/trình duyệt (Chỉ phân tích chuỗi URL) |
| PCA_90pct | 52 | SVM (Linear, C=1) | LINEAR | 0.9326 | 0.9319 | 0.9335 | 0.9327 | 0.0682 | 0.9781 | 0.9766 | 0.0137 | 3002 | 32.83 | 53.94 | 0.279 | 0.12 | 8181817.2 | Tường lửa tối ưu bộ nhớ (Giảm ~36% chiều, giữ 90% phương sai) |
| PCA_90pct | 52 | SVM (RBF, C=10, gamma=scale – Tuned) | RBF | 0.9554 | 0.9586 | 0.9519 | 0.9552 | 0.0411 | 0.9876 | 0.9843 | 0.0268 | 1545 | 16.9 | 580.59 | 207.283 | 90.67 | 11028.4 | Tường lửa tối ưu bộ nhớ (Giảm ~36% chiều, giữ 90% phương sai) |
| FactorAnalysis_1_3 | 27 | SVM (Linear, C=1) | LINEAR | 0.9217 | 0.9228 | 0.9204 | 0.9216 | 0.077 | 0.9725 | 0.9704 | 0.0132 | 3521 | 38.51 | 16.58 | 0.229 | 0.1 | 9999995.2 | Nén nhân tố ẩn 1/3 chiều (27D – Khảo sát giảm chiều sâu) |
| FactorAnalysis_1_3 | 27 | SVM (RBF, C=10, gamma=scale – Tuned) | RBF | 0.9506 | 0.9502 | 0.951 | 0.9506 | 0.0499 | 0.9849 | 0.9813 | 0.0289 | 1497 | 16.37 | 513.11 | 201.51 | 88.15 | 11344.3 | Nén nhân tố ẩn 1/3 chiều (27D – Khảo sát giảm chiều sâu) |

