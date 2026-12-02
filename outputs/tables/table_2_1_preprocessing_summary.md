# Tổng Hợp Kết Quả Tiền Xử Lý Dữ Liệu (Mục 2.1)

## 1. Tổng Quan Cấu Trúc & Làm Sạch Dữ Liệu

| Hạng mục | Giá trị |
| --- | --- |
| Số bản ghi dữ liệu gốc | 11430 |
| Tổng số cột dữ liệu gốc | 89 |
| Số đặc trưng nhóm URL (gốc -> sau làm sạch) | 56 -> 55 |
| Số đặc trưng nhóm HTML (gốc -> sau làm sạch) | 24 -> 19 |
| Số đặc trưng nhóm External (gốc -> sau làm sạch) | 7 -> 7 |
| Tổng số đặc trưng đầu vào X (gốc -> sau làm sạch) | 87 -> 81 |
| Phân phối nhãn gốc (legitimate / phishing) | 5715 (50.0%) / 5715 (50.0%) |
| Tổng số ô khuyết (NaN) | 0 |
| Số bản ghi trùng lặp hoàn toàn (89 cột) | 0 |
| Số bản ghi trùng lặp cột `url` (đã loại bỏ) | 1 |
| Số bản ghi trùng vector đặc trưng (giữ nguyên) | 174 |
| Số cột phương sai bằng 0 đã loại bỏ | 6 |
| Danh sách cột phương sai bằng 0 | nb_or, ratio_nullHyperlinks, ratio_intRedirection, ratio_intErrors, submit_email, sfh |
| Số bản ghi sạch cuối cùng | 11429 |
| Phân phối nhãn sau làm sạch (0=legitimate / 1=phishing) | 5715 / 5714 |

## 2. Phân Tích Giá Trị Đặc Biệt Nhóm External (`-1` / Giá Trị Âm)

| feature | n_negative | pct_negative | n_eq_minus_1 | n_other_negative | legitimate_neg_pct | phishing_neg_pct | min_value | max_value | valid_mean | valid_median | handling_strategy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| whois_registered_domain | 0 | 0.0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0729 | 0.0 | Không có giá trị âm; chuẩn hóa trực tiếp bằng StandardScaler trên tập train. |
| domain_registration_length | 46 | 0.4 | 46 | 0 | 0.56 | 0.24 | -1.0 | 29829.0 | 494.5264 | 245.0 | Giữ nguyên giá trị mã hóa âm (không xóa bản ghi) vì phản ánh trạng thái không tra cứu được WHOIS và mang tín hiệu phân biệt lớp. |
| domain_age | 1837 | 16.07 | 1781 | 56 | 14.75 | 17.39 | -12.0 | 12874.0 | 4840.694 | 5076.0 | Giữ nguyên giá trị mã hóa âm (không xóa bản ghi) vì phản ánh trạng thái không tra cứu được WHOIS và mang tín hiệu phân biệt lớp. |
| web_traffic | 0 | 0.0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 10767986.0 | 856756.6433 | 1651.0 | Không có giá trị âm; chuẩn hóa trực tiếp bằng StandardScaler trên tập train. |
| dns_record | 0 | 0.0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0201 | 0.0 | Không có giá trị âm; chuẩn hóa trực tiếp bằng StandardScaler trên tập train. |
| google_index | 0 | 0.0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.5339 | 1.0 | Không có giá trị âm; chuẩn hóa trực tiếp bằng StandardScaler trên tập train. |
| page_rank | 0 | 0.0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 10.0 | 3.1857 | 3.0 | Không có giá trị âm; chuẩn hóa trực tiếp bằng StandardScaler trên tập train. |

## 3. Tóm Tắt 03 Kịch Bản Chia Phân Tầng Dùng Chung (Zero Data Leakage)

| split_name | ratio_label | test_size | n_train | n_val | train_legitimate | train_phishing | train_phishing_pct | val_legitimate | val_phishing | val_phishing_pct | scaler | random_state |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| split_4_1 | 4:1 (80% - 20%) | 0.2 | 9143 | 2286 | 4572 | 4571 | 49.99 | 1143 | 1143 | 50.0 | standard | 42 |
| split_7_3 | 7:3 (70% - 30%) | 0.3 | 8000 | 3429 | 4000 | 4000 | 50.0 | 1715 | 1714 | 49.99 | standard | 42 |
| split_6_4 | 6:4 (60% - 40%) | 0.4 | 6857 | 4572 | 3429 | 3428 | 49.99 | 2286 | 2286 | 50.0 | standard | 42 |

## 4. Top 15 Đặc Trưng Tương Quan Mạnh Nhất Với Nhãn `status` (`phishing=1`)

| feature | group | pearson_r | abs_pearson_r |
| --- | --- | --- | --- |
| google_index | External | 0.7311 | 0.7311 |
| page_rank | External | -0.5112 | 0.5112 |
| nb_www | URL | -0.4434 | 0.4434 |
| ratio_digits_url | URL | 0.3564 | 0.3564 |
| domain_in_title | HTML | 0.3428 | 0.3428 |
| nb_hyperlinks | HTML | -0.3426 | 0.3426 |
| phish_hints | URL | 0.3354 | 0.3354 |
| domain_age | External | -0.332 | 0.332 |
| ip | URL | 0.3218 | 0.3218 |
| nb_qm | URL | 0.2944 | 0.2944 |
| length_url | URL | 0.2486 | 0.2486 |
| ratio_intHyperlinks | HTML | -0.2439 | 0.2439 |
| nb_slash | URL | 0.2422 | 0.2422 |
| length_hostname | URL | 0.2383 | 0.2383 |
| nb_eq | URL | 0.2334 | 0.2334 |

