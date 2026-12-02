# Tổng Hợp Kết Quả Giảm Chiều & Trực Quan Hóa Dữ Liệu (Mục 2.2)

- Phép chia tham chiếu (Zero Data Leakage): `split_4_1` (chỉ `fit` trên tập `train`, `transform` lên `val`).
- Số chiều đầu vào sau làm sạch: **81** đặc trưng.
- Mốc giảm còn 1/3 số chiều: **27** chiều.
- Mốc bảo tồn $\ge 90\%$ phương sai (PCA): **52** chiều.
- Mốc bảo tồn $\ge 95\%$ phương sai (PCA): **60** chiều.

## 1. Phương Sai Giải Thích Của PCA Theo Các Mốc Số Chiều

| n_components | dim_reduction_pct | component_k_evr_pct | cumulative_evr_pct | milestone_note |
| --- | --- | --- | --- | --- |
| 2 | 97.53 | 5.416 | 15.65 | Trực quan hóa 2D (PC1–PC2) |
| 4 | 95.06 | 4.569 | 24.96 | 4 thành phần chính đầu tiên |
| 6 | 92.59 | 3.396 | 31.97 | 6 thành phần chính đầu tiên (Pairplot) |
| 10 | 87.65 | 2.165 | 41.77 | 10 thành phần chính đầu tiên |
| 20 | 75.31 | 1.331 | 57.33 | 20 thành phần chính đầu tiên |
| 27 | 66.67 | 1.225 | 66.22 | Giảm còn 1/3 số chiều sau làm sạch (81/3) |
| 29 | 64.2 | 1.184 | 68.6 | Mốc 29 chiều (~1/3 của 87 đặc trưng gốc) |
| 52 | 35.8 | 0.709 | 90.34 | Ngưỡng bảo tồn >= 90% phương sai (Mục 2.4a) |
| 60 | 25.93 | 0.504 | 95.09 | Ngưỡng bảo tồn >= 95% phương sai |
| 81 | 0.0 | 0.005 | 100.0 | Toàn bộ không gian đặc trưng sạch |

## 2. So Sánh Định Lượng PCA vs. Factor Analysis (và t-SNE 2D)

| method | n_components | scenario | variance_explained_pct | train_recon_mse | val_recon_mse | max_abs_corr_status | val_class_silhouette_2d | val_class_silhouette_full | fit_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PCA | 6 | Trực quan hóa 6 thành phần đầu | 31.97 | 0.6803 | 0.62 | 0.4333 | 0.2 | 0.1452 | 0.006 |
| Factor Analysis | 6 | So sánh trực tiếp 6 nhân tố ẩn | 27.66 | 0.7092 | 0.6482 | 0.2897 | 0.0632 | 0.0913 | 0.842 |
| PCA | 27 | Giảm còn 1/3 chiều (27 chiều) | 66.22 | 0.3378 | 0.3215 | 0.4333 | 0.2 | 0.0836 | 0.006 |
| Factor Analysis | 27 | Giảm còn 1/3 chiều (27 nhân tố) | 51.08 | 0.4417 | 0.3776 | 0.3986 | 0.0632 | 0.0543 | 0.743 |
| PCA | 52 | Bảo tồn >= 90% phương sai (52 chiều) | 90.34 | 0.0966 | 0.102 | 0.4333 | 0.2 | 0.0647 | 0.007 |
| t-SNE (2D Visual) | 2 | Trực quan hóa phi tuyến 2D (tập Validation) | nan | nan | nan | 0.5976 | 0.2371 | 0.2371 | 6.299 |

## 3. Thống Kê & Tương Quan Nhãn Của 10 Thành Phần Chính Đầu Tiên (PCA)

| component | std | skewness | explained_var_pct | cumulative_var_pct | corr_with_status | top_contributing_features |
| --- | --- | --- | --- | --- | --- | --- |
| PC1 | 2.8798 | 4.2947 | 10.237 | 10.237 | 0.4333 | length_url (+0.29), length_words_raw (+0.29), nb_eq (+0.26) |
| PC2 | 2.0947 | 0.9795 | 5.416 | 15.654 | 0.4205 | avg_words_raw (+0.32), avg_word_host (+0.30), shortest_word_host (+0.28) |
| PC3 | 1.9594 | -0.5186 | 4.739 | 20.393 | -0.0261 | ratio_intHyperlinks (+0.36), links_in_tags (+0.35), ratio_extHyperlinks (-0.34) |
| PC4 | 1.9238 | 1.3082 | 4.569 | 24.961 | 0.3452 | ratio_digits_host (+0.29), page_rank (-0.28), abnormal_subdomain (+0.26) |
| PC5 | 1.7102 | -1.6885 | 3.611 | 28.572 | 0.0758 | avg_word_host (+0.32), avg_word_path (-0.32), longest_word_host (+0.31) |
| PC6 | 1.6585 | 1.12 | 3.396 | 31.968 | -0.155 | ratio_digits_host (+0.28), empty_title (-0.28), abnormal_subdomain (+0.25) |
| PC7 | 1.5343 | -1.3301 | 2.906 | 34.874 | 0.0716 | length_hostname (+0.36), nb_subdomains (+0.34), shortest_word_host (-0.29) |
| PC8 | 1.4322 | 0.3094 | 2.532 | 37.406 | 0.0535 | phish_hints (+0.28), prefix_suffix (+0.28), nb_slash (+0.27) |
| PC9 | 1.334 | -0.2651 | 2.197 | 39.602 | -0.012 | domain_age (+0.28), nb_slash (+0.25), web_traffic (-0.25) |
| PC10 | 1.3243 | 0.6226 | 2.165 | 41.767 | -0.1649 | nb_www (+0.40), domain_in_brand (-0.26), nb_dots (+0.24) |

## 4. Thống Kê & Tương Quan Nhãn Của 10 Nhân Tố Ẩn Đầu Tiên (Factor Analysis)

| component | std | skewness | explained_var_pct | cumulative_var_pct | corr_with_status | top_contributing_features |
| --- | --- | --- | --- | --- | --- | --- |
| FA1 | 0.9983 | 11.8637 | 6.295 | 6.295 | 0.2594 | longest_words_raw (+0.98), longest_word_path (+0.97), avg_words_raw (+0.76) |
| FA2 | 0.9971 | 1.4839 | 3.925 | 10.22 | 0.1303 | avg_word_host (+0.96), longest_word_host (+0.81), shortest_word_host (+0.76) |
| FA3 | 0.9934 | 4.7549 | 6.723 | 16.943 | 0.181 | length_words_raw (+0.88), nb_eq (+0.74), nb_and (+0.74) |
| FA4 | 0.9819 | 0.8491 | 2.102 | 19.046 | -0.151 | shortest_word_host (-0.58), length_hostname (+0.53), longest_word_host (+0.50) |
| FA5 | 0.9786 | 0.4232 | 4.012 | 23.058 | 0.1854 | ratio_intHyperlinks (-0.90), links_in_tags (-0.77), ratio_extHyperlinks (+0.70) |
| FA6 | 0.9652 | -0.5412 | 1.868 | 24.926 | -0.1317 | nb_eq (-0.53), nb_and (-0.48), nb_slash (+0.41) |
| FA7 | 0.9544 | 1.4176 | 4.126 | 29.052 | 0.4532 | page_rank (-0.61), empty_title (+0.52), ratio_digits_host (+0.51) |
| FA8 | 0.9412 | 2.0987 | 2.881 | 31.934 | 0.0329 | ratio_digits_host (+0.66), abnormal_subdomain (+0.53), empty_title (-0.51) |
| FA9 | 0.9105 | 0.3855 | 1.886 | 33.82 | -0.2825 | page_rank (+0.58), domain_age (+0.39), domain_in_brand (+0.37) |
| FA10 | 0.8765 | 1.3097 | 1.747 | 35.567 | -0.2155 | ip (-0.41), ratio_digits_url (-0.36), http_in_path (+0.33) |

