# Bảng Tổng Hợp Đối Sánh 04 Mô Hình Phân Loại Chủ Lực (Nhóm 1 – 2 – 3, Mục 2.4)

> Tổng hợp thống nhất trên cùng bộ chia phân tầng (`4:1`, `7:3`, `6:4`, `random_state=42`, Zero Data Leakage) từ kết quả thực nghiệm của cả 03 thành viên.

## 1. Đối Sánh Đầy Đủ 04 Mô Hình Trên Kịch Bản Chuẩn 4:1 (Gốc vs. Giảm Chiều vs. URL-Only)

| Không gian đặc trưng | Nhóm | Mô hình | Cách tiếp cận | Train F1 | Val F1 | Overfit (Tr−Val) | Val Acc | Precision | Recall | FPR | ROC-AUC | Suy luận (µs/URL) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gốc chuẩn hóa (Full 81D) | Nhóm 1 | Gaussian Naïve Bayes | Sinh (Generative) – Phi tuyến (QDA đường chéo) | 0.66 | 0.6715 | -0.0115 | 0.7428 | 0.9289 | 0.5258 | 0.0402 | 0.926 | 1.38 |
| Gốc chuẩn hóa (Full 81D) | Nhóm 1 | Decision Tree (Pruned) | Phân biệt (Discriminative) – Phi tuyến (Phân vùng trục) | 0.9432 | 0.9285 | 0.0147 | 0.9287 | 0.9313 | 0.9256 | 0.0682 | 0.9665 | 0.3 |
| Gốc chuẩn hóa (Full 81D) | Nhóm 2 | Logistic Regression (L2) | Phân biệt (Discriminative) – Tuyến tính | 0.9509 | 0.9372 | 0.0137 | 0.9374 | 0.9409 | 0.9335 | 0.0586 | 0.9803 | 0.52 |
| Gốc chuẩn hóa (Full 81D) | Nhóm 3 | SVM (Kernel RBF) | Phân biệt (Discriminative) – Phi tuyến lề cực đại | 0.9909 | 0.9632 | 0.0277 | 0.9633 | 0.9641 | 0.9624 | 0.0359 | 0.9895 | 98.14 |
| Giảm chiều PCA 90% (52D) | Nhóm 1 | Gaussian Naïve Bayes | Sinh (Generative) – Phi tuyến (QDA đường chéo) | 0.6027 | 0.6134 | -0.0106 | 0.7038 | 0.8832 | 0.4698 | 0.0621 | 0.879 | 0.66 |
| Giảm chiều PCA 90% (52D) | Nhóm 1 | Decision Tree (Pruned) | Phân biệt (Discriminative) – Phi tuyến (Phân vùng trục) | 0.9238 | 0.8935 | 0.0304 | 0.8937 | 0.8954 | 0.8915 | 0.1041 | 0.9407 | 0.2 |
| Giảm chiều PCA 90% (52D) | Nhóm 2 | Logistic Regression (L2) | Phân biệt (Discriminative) – Tuyến tính | 0.9461 | 0.9302 | 0.0159 | 0.93 | 0.9278 | 0.9326 | 0.0726 | 0.9783 | 0.24 |
| Giảm chiều PCA 90% (52D) | Nhóm 3 | SVM (Kernel RBF) | Phân biệt (Discriminative) – Phi tuyến lề cực đại | 0.982 | 0.9552 | 0.0268 | 0.9554 | 0.9586 | 0.9519 | 0.0411 | 0.9876 | 90.67 |
| Giảm chiều FA 1/3 (27D) | Nhóm 1 | Gaussian Naïve Bayes | Sinh (Generative) – Phi tuyến (QDA đường chéo) | 0.6517 | 0.6681 | -0.0163 | 0.7266 | 0.85 | 0.5503 | 0.0971 | 0.8624 | 0.58 |
| Giảm chiều FA 1/3 (27D) | Nhóm 1 | Decision Tree (Pruned) | Phân biệt (Discriminative) – Phi tuyến (Phân vùng trục) | 0.9189 | 0.9023 | 0.0167 | 0.902 | 0.8999 | 0.9046 | 0.1006 | 0.9352 | 0.35 |
| Giảm chiều FA 1/3 (27D) | Nhóm 2 | Logistic Regression (L2) | Phân biệt (Discriminative) – Tuyến tính | 0.9349 | 0.9223 | 0.0125 | 0.9226 | 0.9252 | 0.9195 | 0.0744 | 0.9728 | 0.23 |
| Giảm chiều FA 1/3 (27D) | Nhóm 3 | SVM (Kernel RBF) | Phân biệt (Discriminative) – Phi tuyến lề cực đại | 0.9794 | 0.9506 | 0.0289 | 0.9506 | 0.9502 | 0.951 | 0.0499 | 0.9849 | 88.15 |
| Chỉ đặc trưng URL (55D) | Nhóm 1 | Gaussian Naïve Bayes | Sinh (Generative) – Phi tuyến (QDA đường chéo) | 0.6315 | 0.6357 | -0.0042 | 0.7222 | 0.9233 | 0.4847 | 0.0402 | 0.8666 | 0.44 |
| Chỉ đặc trưng URL (55D) | Nhóm 1 | Decision Tree (Pruned) | Phân biệt (Discriminative) – Phi tuyến (Phân vùng trục) | 0.8785 | 0.871 | 0.0076 | 0.8683 | 0.8538 | 0.8889 | 0.1522 | 0.9293 | 0.2 |
| Chỉ đặc trưng URL (55D) | Nhóm 2 | Logistic Regression (L2) | Phân biệt (Discriminative) – Tuyến tính | 0.8485 | 0.8439 | 0.0046 | 0.8482 | 0.8685 | 0.8206 | 0.1242 | 0.9367 | 0.31 |
| Chỉ đặc trưng URL (55D) | Nhóm 3 | SVM (Kernel RBF) | Phân biệt (Discriminative) – Phi tuyến lề cực đại | 0.9337 | 0.904 | 0.0298 | 0.9042 | 0.906 | 0.902 | 0.0936 | 0.9664 | 164.93 |

## 2. Độ Ổn Định Qua Đủ 03 Tỷ Lệ Chia (`4:1`, `7:3`, `6:4`) – Dữ Liệu Gốc (81D) vs. PCA 90% (52D)

| Tỷ lệ chia | Không gian | Nhóm | Mô hình | Train F1 | Val F1 | Overfit (Tr−Val) | Val Acc | Recall | ROC-AUC | Suy luận (µs/URL) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4:1 (80% - 20%) | Gốc chuẩn hóa (Full 81D) | Nhóm 1 | Gaussian Naïve Bayes | 0.66 | 0.6715 | -0.0115 | 0.7428 | 0.5258 | 0.926 | 1.38 |
| 4:1 (80% - 20%) | Gốc chuẩn hóa (Full 81D) | Nhóm 1 | Decision Tree (Pruned) | 0.9432 | 0.9285 | 0.0147 | 0.9287 | 0.9256 | 0.9665 | 0.3 |
| 4:1 (80% - 20%) | Gốc chuẩn hóa (Full 81D) | Nhóm 2 | Logistic Regression (L2) | 0.9509 | 0.9372 | 0.0137 | 0.9374 | 0.9335 | 0.9803 | 0.52 |
| 4:1 (80% - 20%) | Gốc chuẩn hóa (Full 81D) | Nhóm 3 | SVM (Kernel RBF) | 0.9909 | 0.9632 | 0.0277 | 0.9633 | 0.9624 | 0.9895 | 98.14 |
| 4:1 (80% - 20%) | Giảm chiều PCA 90% (52D) | Nhóm 1 | Gaussian Naïve Bayes | 0.6027 | 0.6134 | -0.0106 | 0.7038 | 0.4698 | 0.879 | 0.66 |
| 4:1 (80% - 20%) | Giảm chiều PCA 90% (52D) | Nhóm 1 | Decision Tree (Pruned) | 0.9238 | 0.8935 | 0.0304 | 0.8937 | 0.8915 | 0.9407 | 0.2 |
| 4:1 (80% - 20%) | Giảm chiều PCA 90% (52D) | Nhóm 2 | Logistic Regression (L2) | 0.9461 | 0.9302 | 0.0159 | 0.93 | 0.9326 | 0.9783 | 0.24 |
| 4:1 (80% - 20%) | Giảm chiều PCA 90% (52D) | Nhóm 3 | SVM (Kernel RBF) | 0.982 | 0.9552 | 0.0268 | 0.9554 | 0.9519 | 0.9876 | 90.67 |
| 7:3 (70% - 30%) | Gốc chuẩn hóa (Full 81D) | Nhóm 1 | Gaussian Naïve Bayes | 0.6531 | 0.6739 | -0.0208 | 0.7451 | 0.5268 | 0.9289 | 1.4 |
| 7:3 (70% - 30%) | Gốc chuẩn hóa (Full 81D) | Nhóm 1 | Decision Tree (Pruned) | 0.9429 | 0.9265 | 0.0164 | 0.9265 | 0.9265 | 0.9649 | 0.36 |
| 7:3 (70% - 30%) | Gốc chuẩn hóa (Full 81D) | Nhóm 2 | Logistic Regression (L2) | 0.9492 | 0.942 | 0.0072 | 0.9423 | 0.9382 | 0.9831 | 0.25 |
| 7:3 (70% - 30%) | Gốc chuẩn hóa (Full 81D) | Nhóm 3 | SVM (Kernel RBF) | 0.992 | 0.962 | 0.03 | 0.9621 | 0.9592 | 0.9892 | 92.04 |
| 7:3 (70% - 30%) | Giảm chiều PCA 90% (52D) | Nhóm 1 | Gaussian Naïve Bayes | 0.5933 | 0.6133 | -0.02 | 0.7025 | 0.472 | 0.881 | 0.96 |
| 7:3 (70% - 30%) | Giảm chiều PCA 90% (52D) | Nhóm 1 | Decision Tree (Pruned) | 0.9286 | 0.8951 | 0.0335 | 0.8941 | 0.9032 | 0.9434 | 0.18 |
| 7:3 (70% - 30%) | Giảm chiều PCA 90% (52D) | Nhóm 2 | Logistic Regression (L2) | 0.9448 | 0.9359 | 0.0089 | 0.9358 | 0.9376 | 0.9812 | 0.7 |
| 7:3 (70% - 30%) | Giảm chiều PCA 90% (52D) | Nhóm 3 | SVM (Kernel RBF) | 0.9822 | 0.9574 | 0.0248 | 0.9574 | 0.9568 | 0.9877 | 88.42 |
| 6:4 (60% - 40%) | Gốc chuẩn hóa (Full 81D) | Nhóm 1 | Gaussian Naïve Bayes | 0.6586 | 0.6702 | -0.0116 | 0.741 | 0.5262 | 0.9255 | 1.14 |
| 6:4 (60% - 40%) | Gốc chuẩn hóa (Full 81D) | Nhóm 1 | Decision Tree (Pruned) | 0.9469 | 0.9335 | 0.0134 | 0.9333 | 0.9361 | 0.9651 | 0.44 |
| 6:4 (60% - 40%) | Gốc chuẩn hóa (Full 81D) | Nhóm 2 | Logistic Regression (L2) | 0.9492 | 0.9429 | 0.0063 | 0.9431 | 0.9388 | 0.9834 | 0.75 |
| 6:4 (60% - 40%) | Gốc chuẩn hóa (Full 81D) | Nhóm 3 | SVM (Kernel RBF) | 0.992 | 0.9594 | 0.0326 | 0.9595 | 0.9563 | 0.9891 | 81.74 |
| 6:4 (60% - 40%) | Giảm chiều PCA 90% (52D) | Nhóm 1 | Gaussian Naïve Bayes | 0.6363 | 0.6523 | -0.0159 | 0.7248 | 0.5162 | 0.888 | 1.04 |
| 6:4 (60% - 40%) | Giảm chiều PCA 90% (52D) | Nhóm 1 | Decision Tree (Pruned) | 0.9362 | 0.9025 | 0.0337 | 0.9018 | 0.909 | 0.9374 | 0.12 |
| 6:4 (60% - 40%) | Giảm chiều PCA 90% (52D) | Nhóm 2 | Logistic Regression (L2) | 0.943 | 0.9397 | 0.0033 | 0.9396 | 0.9405 | 0.9818 | 0.33 |
| 6:4 (60% - 40%) | Giảm chiều PCA 90% (52D) | Nhóm 3 | SVM (Kernel RBF) | 0.9827 | 0.953 | 0.0297 | 0.953 | 0.9536 | 0.9872 | 73.7 |

## 3. Trung Bình Hiệu Năng Qua 03 Tỷ Lệ Chia & Vai Trò Kiến Trúc Triển Khai 2 Tầng

| Không gian | Nhóm | Mô hình | Val F1 (TB ± SD) | Val Acc (TB) | Recall (TB) | FPR (TB) | ROC-AUC (TB) | Overfit F1 (TB) | Suy luận TB (µs/URL) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gốc chuẩn hóa (Full 81D) | Nhóm 1 | Gaussian Naïve Bayes | 0.6719 ± 0.0015 | 0.7430 | 0.5263 | 0.0404 | 0.9268 | -0.0146 | 1.31 |
| Gốc chuẩn hóa (Full 81D) | Nhóm 1 | Decision Tree (Pruned) | 0.9295 ± 0.0029 | 0.9295 | 0.9294 | 0.0704 | 0.9655 | +0.0148 | 0.37 |
| Gốc chuẩn hóa (Full 81D) | Nhóm 2 | Logistic Regression (L2) | 0.9407 ± 0.0025 | 0.9409 | 0.9368 | 0.0549 | 0.9823 | +0.0091 | 0.51 |
| Gốc chuẩn hóa (Full 81D) | Nhóm 3 | SVM (Kernel RBF) | 0.9615 ± 0.0016 | 0.9616 | 0.9593 | 0.0360 | 0.9893 | +0.0301 | 90.64 |
| Giảm chiều PCA 90% (52D) | Nhóm 1 | Gaussian Naïve Bayes | 0.6263 ± 0.0184 | 0.7104 | 0.4860 | 0.0652 | 0.8827 | -0.0155 | 0.89 |
| Giảm chiều PCA 90% (52D) | Nhóm 1 | Decision Tree (Pruned) | 0.8970 ± 0.0039 | 0.8965 | 0.9012 | 0.1081 | 0.9405 | +0.0325 | 0.17 |
| Giảm chiều PCA 90% (52D) | Nhóm 2 | Logistic Regression (L2) | 0.9353 ± 0.0039 | 0.9351 | 0.9369 | 0.0666 | 0.9804 | +0.0094 | 0.42 |
| Giảm chiều PCA 90% (52D) | Nhóm 3 | SVM (Kernel RBF) | 0.9552 ± 0.0018 | 0.9553 | 0.9541 | 0.0436 | 0.9875 | +0.0271 | 84.26 |
| Giảm chiều FA 1/3 (27D) | Nhóm 1 | Gaussian Naïve Bayes | 0.6594 ± 0.0062 | 0.7224 | 0.5374 | 0.0925 | 0.8656 | -0.0128 | 0.45 |
| Giảm chiều FA 1/3 (27D) | Nhóm 1 | Decision Tree (Pruned) | 0.8971 ± 0.0058 | 0.8958 | 0.9080 | 0.1165 | 0.9342 | +0.0280 | 0.25 |
| Giảm chiều FA 1/3 (27D) | Nhóm 2 | Logistic Regression (L2) | 0.9275 ± 0.0038 | 0.9277 | 0.9252 | 0.0697 | 0.9761 | +0.0064 | 0.15 |
| Giảm chiều FA 1/3 (27D) | Nhóm 3 | SVM (Kernel RBF) | 0.9521 ± 0.0011 | 0.9521 | 0.9505 | 0.0463 | 0.9859 | +0.0283 | 78.77 |
| Chỉ đặc trưng URL (55D) | Nhóm 1 | Gaussian Naïve Bayes | 0.6399 ± 0.0031 | 0.7247 | 0.4894 | 0.0400 | 0.8675 | -0.0117 | 0.85 |
| Chỉ đặc trưng URL (55D) | Nhóm 1 | Decision Tree (Pruned) | 0.8704 ± 0.0016 | 0.8673 | 0.8915 | 0.1569 | 0.9300 | +0.0107 | 0.17 |
| Chỉ đặc trưng URL (55D) | Nhóm 2 | Logistic Regression (L2) | 0.8493 ± 0.0038 | 0.8535 | 0.8253 | 0.1182 | 0.9391 | -0.0031 | 0.24 |
| Chỉ đặc trưng URL (55D) | Nhóm 3 | SVM (Kernel RBF) | 0.9043 ± 0.0002 | 0.9046 | 0.9014 | 0.0921 | 0.9665 | +0.0287 | 151.67 |

### Đề xuất Kiến trúc Triển khai 2 Tầng (Browser Edge + Enterprise Firewall)
- **Tầng 1 – Lọc sớm tức thời trên Trình duyệt / Edge (URL-Only 55D)**: Kết hợp **`Decision Tree (Pruned)`** (`~0.17 µs/URL`, `Recall ≈ 89.2%`, `F1 ≈ 0.870`) hoặc **`Logistic Regression (L2)`** (`~0.24 µs/URL`, `ROC-AUC ≈ 0.939`, thông lượng > 4 triệu URL/giây) để chặn tức thời các đường link lừa đảo rõ ràng hoặc cho qua các tên miền uy tín mà không cần tải DOM/truy vấn WHOIS.
- **Tầng 2 – Kiểm tra sâu trên Tường lửa Doanh nghiệp (Full 81D hoặc PCA 90% 52D)**: Các URL nghi ngờ hoặc đi qua proxy doanh nghiệp được trích xuất đủ 81 đặc trưng (URL + HTML + External) và đưa vào **`SVM Kernel RBF (C=10, γ=scale)`** để đạt độ chính xác cao nhất toàn dự án (**`Val F1 = 0.9632`**, **`Recall = 96.24%`**, **`FPR = 3.59%`**, **`ROC-AUC = 0.9895`** trên `4:1`), chấp nhận độ trễ ~`98 µs/URL` (~10.200 URL/giây) hoàn toàn phù hợp cho máy chủ tường lửa.
