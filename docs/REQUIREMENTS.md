# YÊU CẦU ĐỐI VỚI PROJECT MÔN MACHINE LEARNING

> Tài liệu này tổng hợp đầy đủ yêu cầu chung của học phần, quy định từ tài liệu gợi ý đề tài (`project_ideas` – Nhóm bài toán Phân loại) và thông tin đề tài nhóm đã lựa chọn. Đây là tài liệu tham chiếu gốc (Single Source of Truth) cho cả nhóm và AI Agent trong suốt quá trình thực hiện.

---

## 0. Thông tin Đề tài Đã Chọn

- **Tên đề tài**: Nghiên cứu và xây dựng hệ thống tự động nhận diện sớm các trang web lừa đảo (Web Page Phishing Detection), định hướng tích hợp vào trình duyệt hoặc hệ thống tường lửa doanh nghiệp để tự động chặn các đường link giả mạo ngân hàng, trang đăng nhập đánh cắp tài khoản.
- **Nhóm bài toán chính**: Nhóm 2 – Bài toán Phân loại (Classification), kết hợp Phân cụm (Clustering), Giảm chiều dữ liệu (Dimensionality Reduction) và mở rộng Hồi quy trên điểm hàm quyết định (Decision Score Regression).
- **Bộ dữ liệu (Dataset)**:
  - **Tên**: Web Page Phishing Detection Dataset
  - **Liên kết gốc**: https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset
  - **Quy mô & Cấu trúc**: Khoảng 11.430 – 11.432 bản ghi, gồm 89 trường (1 trường `url`, 87 đặc trưng trích xuất từ cấu trúc URL, nội dung HTML/DOM và truy vấn bên ngoài, cùng 1 trường nhãn đầu ra `status`).
  - **Nhãn đầu ra (`status`)**: Nhị phân (`legitimate` / `phishing`).

---

## 1. Yêu Cầu Chung & Sản Phẩm Cần Nộp

### 1.1. Phân nhóm & Phân công
- Mỗi nhóm thực hiện đề tài có **tối đa 03 thành viên** (không khuyến khích 01 thành viên; không có đề tài độc lập để đánh giá kỹ năng làm việc nhóm).
- **Trách nhiệm cá nhân**: Mỗi thành viên bắt buộc thực hiện **ít nhất 01 mô hình/phương pháp đã học**, nắm vững cơ sở lý thuyết, trực tiếp phân tích và giải thích kết quả thực nghiệm của phần mình phụ trách.
- **Trách nhiệm phối hợp nhóm**: Cùng tiền xử lý dữ liệu; đánh giá, nhận xét và so sánh kết quả giữa các phương pháp cùng mục đích, cũng như so sánh trước/sau khi xử lý dữ liệu (ví dụ: trước và sau khi giảm chiều).
- **Quy tắc chống trùng lặp đăng ký**: Các nhóm khác nhau cần có dữ liệu khác nhau và ít nhất 02 mô hình khác nhau (ưu tiên theo thời gian đăng ký).

### 1.2. Hồ sơ sản phẩm bàn giao (Deliverables)
1. **01 Báo cáo tiểu luận (Report – bản mềm)**:
   - **Hình thức**: Khoảng **15 – 20 trang khổ A4**, font **Times New Roman cỡ 13**, căn lề giãn đều hai bên (Justified), khoảng cách dòng **1.3 – 1.5**.
   - **Nội dung bắt buộc**:
     1. Đặt vấn đề & Giới thiệu bài toán, tổng quan phương pháp.
     2. Cơ sở lý thuyết của các phương pháp sử dụng.
     3. Mô tả, thống kê sơ bộ, tiền xử lý, giảm chiều và trực quan hóa dữ liệu.
     4. Kết quả thực nghiệm (phân cụm, phân loại đa kịch bản, mở rộng hồi quy), đánh giá, so sánh và giải thích.
     5. Kết luận (tổng kết đóng góp, hạn chế và hướng cải tiến / tích hợp thực tế).
2. **Hệ thống chương trình nguồn thực nghiệm (Source Code)**:
   - Đầy đủ mã nguồn có thể tái lập kết quả (reproducible).
   - Đặt trên không gian lưu trữ mạng (GitHub/GitLab...) với liên kết chính xác và quyền truy cập đầy đủ.
   - **LƯU Ý QUAN TRỌNG**: **Không gửi kèm trực tiếp tệp dữ liệu nặng** trong gói nộp bài; chỉ cung cấp liên kết tải dữ liệu gốc (hoặc Google Drive nếu có dữ liệu bổ sung) và script/hướng dẫn đặt dữ liệu đúng thư mục.
3. **File text hướng dẫn (`DATA_AND_EXPERIMENTS_GUIDE.txt` / `README.md`)**:
   - Hướng dẫn liên kết lấy dữ liệu, cách tổ chức thư mục dữ liệu, cài đặt môi trường và lệnh chạy từng kịch bản thực nghiệm.
4. **Bản trình chiếu (Slides)**.
5. **Tài liệu / Demo bổ sung (nếu cần)**: Ví dụ prototype API/tiện ích kiểm tra sớm URL độc hại cho trình duyệt hoặc tường lửa.

---

## 2. Yêu Cầu Chi Tiết Về Quy Trình Kỹ Thuật (Theo Khung Bài Toán Phân Loại)

Dự án phải tuân thủ đầy đủ quy trình chuẩn Học máy (Xác định vấn đề $\rightarrow$ Chọn dữ liệu $\rightarrow$ Tiền xử lý & Trích xuất/Giảm chiều $\rightarrow$ Trực quan hóa $\rightarrow$ Mô hình hóa $\rightarrow$ Thực nghiệm đa kịch bản $\rightarrow$ Đánh giá & Giải thích):

### 2.1. Tiền xử lý dữ liệu (Data Preprocessing)
- Đọc dữ liệu, mô tả chi tiết cấu trúc bộ dữ liệu (số bản ghi, danh sách nhóm trường đặc trưng URL / HTML / External, kiểu dữ liệu, phân phối nhãn `status`).
- Thống kê sơ bộ về dữ liệu (mean, std, median, min, max, quartiles, độ lệch phân phối, tỷ lệ cân bằng lớp).
- Làm sạch & xử lý dữ liệu lỗi: kiểm tra giá trị khuyết (`NaN`/null), trùng lặp, sai định dạng, giá trị bất thường/ngoại lai (ví dụ các giá trị âm `-1` mang ý nghĩa không xác định trong các trường external metrics nếu có), tách bỏ cột định danh thô (`url`) khỏi ma trận đặc trưng huấn luyện để tránh rò rỉ dữ liệu.
- Chuyển đổi kiểu dữ liệu phù hợp: mã hóa nhãn `status` (`legitimate` = 0, `phishing` = 1) và xử lý các biến phân loại/rời rạc (One-Hot Encoding hoặc dạng số phù hợp).
- Chuẩn hóa giá trị đặc trưng (`StandardScaler`, `MinMaxScaler` hoặc `RobustScaler` — lưu ý **chỉ `fit` trên tập train**, tránh data leakage).
- Mô tả và thống kê lại dữ liệu sau chuẩn hóa; có thể kết hợp trích xuất/chọn lọc đặc trưng hoặc tăng cường dữ liệu nếu kịch bản yêu cầu.

### 2.2. Phân tích thống kê, Giảm chiều & Trực quan hóa dữ liệu
Thực hiện với **ít nhất 02 phương pháp giảm chiều dữ liệu khác nhau** trên dữ liệu đầu vào (ví dụ: **PCA** kết hợp **TruncatedSVD / Factor Analysis / KernelPCA / LDA / t-SNE / UMAP**):
- Phân tích các tham số thống kê của dữ liệu (theo từng trường quan trọng và tổng thể).
- Chuẩn hóa dữ liệu và đánh giá các thành phần chính (của dữ liệu gốc và sau khi phân tích thành phần chính) theo các tham số thống kê.
- Hiển thị trực quan dữ liệu theo **từng cặp 02 thành phần chính (pairwise scatter plots)**, áp dụng cho khoảng **4 – 6 thành phần chính đầu tiên**.
- Xác định lượng thông tin được bảo tồn thông qua **phương sai giải thích (explained variance ratio & cumulative explained variance)** trong mỗi trường hợp.
- Trực quan hóa mối quan hệ của một số chiều dữ liệu chính với nhãn đầu ra (`status`) để xem xét khả năng tương quan hoặc hình thành cụm tự nhiên.
- So sánh, đánh giá ưu/nhược điểm giữa các phương pháp giảm chiều đã thực hiện.

### 2.3. Phân cụm dữ liệu (Unsupervised Clustering)
Chọn thực hiện **ít nhất 01 phương pháp** (khuyến khích 02 phương pháp để so sánh sâu hơn) trong số:
1. **K-Means**
2. **GMM** (Gaussian Mixture Model – thuật toán EM)
3. **DBSCAN**

**Yêu cầu cụ thể**:
- Loại bỏ trường nhãn đầu ra (`status`) trước khi phân cụm; lựa chọn số cụm / siêu tham số phù hợp bằng cơ sở định lượng (Elbow, Silhouette Score, BIC/AIC...).
- Nhận xét mối quan hệ giữa các mẫu dữ liệu đầu vào trong các cụm và đánh giá mức độ tương ứng với nhãn thực tế (`legitimate` vs `phishing`) bằng **các độ đo định lượng** (Silhouette, Davies-Bouldin, Adjusted Rand Index – ARI, Normalized Mutual Information – NMI, Homogeneity/Completeness/Purity).
- Trực quan hóa dữ liệu trên không gian giảm chiều, đánh dấu phân biệt đồng thời **mẫu thuộc mỗi cụm** và **mẫu thuộc mỗi nhãn thực tế** thông qua **màu sắc (color)** và **hình dạng điểm biểu thị (marker shape)**.

### 2.4. Phân loại dữ liệu (Supervised Classification – Bài toán chính)

#### (a) Mô hình hóa & Kịch bản thực nghiệm
- Thực hiện **ít nhất 03 phương pháp phân loại** đã học, đảm bảo có sự đa dạng giữa **tiếp cận sinh (Generative) vs. phân biệt (Discriminative)**, **tuyến tính vs. phi tuyến**, lấy đại diện từ **cả 03 nhóm sau**:
  - **Nhóm 1**: `K-NN`, `Decision Tree` (Cây quyết định / mở rộng Random Forest), `Naïve Bayes` *(mô hình sinh)*.
  - **Nhóm 2**: `Logistic / Softmax Regression` *(tuyến tính phân biệt)*, `Multi-Layer Perceptron (MLP)` *(phi tuyến phân biệt)*.
  - **Nhóm 3**: `SVM` (Support Vector Machine – Linear & Kernel RBF/Poly).
- **Kịch bản chia dữ liệu bắt buộc**: Thực hiện trên tập dữ liệu đã tiền xử lý với các tỷ lệ `train:validation` (hoặc `train:test`) khác nhau, **ít nhất gồm 03 tỷ lệ**:
  - `4:1` (80% – 20%)
  - `7:3` (70% – 30%)
  - `6:4` (60% – 40%)
- **Kịch bản không gian đặc trưng bắt buộc**:
  - Thực hiện với **dữ liệu gốc** (đầy đủ đặc trưng sau tiền xử lý).
  - Thực hiện với **dữ liệu đã giảm chiều**.
- **Kịch bản bổ sung theo biến dữ liệu**: Thử nghiệm phân tích độ nhạy theo khoảng giá trị của biến quan trọng (ví dụ: URL ngắn vs. URL dài, hoặc nhóm chỉ dùng đặc trưng URL sớm vs. toàn bộ đặc trưng HTML + External).
- So sánh kết quả giữa các trường hợp, nhận xét hiện tượng **Overfitting / Underfitting** (đối chiếu kết quả trên tập Train và Validation/Test).
- Áp dụng **các biện pháp hiệu chỉnh (Regularization)** phù hợp (`L1`/`L2` penalty, hệ số `C` trong Logistic/SVM, `alpha` + Dropout/EarlyStopping trong MLP, cắt tỉa `max_depth`/`min_samples_leaf` trong Cây quyết định...) để giảm mức độ overfit và chứng minh hiệu quả bằng số liệu.

#### (b) Đánh giá & Giải thích mối tương quan Dự đoán – Thực tế
- Trực quan hóa tương quan giữa dự đoán và thực tế (Confusion Matrix, ROC Curve & AUC, Precision-Recall Curve, phân phối xác suất dự đoán, phân tích các ca False Positive / False Negative).
- Đánh giá mức độ phù hợp của từng mô hình đối với bài toán chặn trang web lừa đảo (chú trọng cân bằng giữa tỷ lệ bắt trúng Phishing – Recall và tỷ lệ cảnh báo nhầm trang hợp pháp – False Positive Rate, cũng như tốc độ suy luận).
- Giải thích rõ nguyên nhân toán học / đặc thù dữ liệu đằng sau các nhận định trên.

#### (c) Chuyển đổi sang bài toán Hồi quy (Decision Score / Logit Regression)
- Xét một phương pháp thuộc **Nhóm 2** (giá trị hàm logit / xác suất đầu ra của Logistic/Softmax/MLP) hoặc **Nhóm 3** (giá trị hàm quyết định `decision_function` / margin score của SVM) cho lớp mục tiêu (`phishing`), sử dụng giá trị liên tục này làm **nhãn đầu ra mới** để chuyển về bài toán **Hồi quy (Regression)**.
- Chia dữ liệu `train:test` tương ứng với ý (a) (`4:1`, `7:3`, `6:4`).
- Thực hiện **ít nhất 02 mô hình hồi quy** (ví dụ: Linear/Ridge/Lasso Regression, K-NN Regressor, SVR, MLP Regressor...) trên tập dữ liệu với đầu ra mới xây dựng trong **02 trường hợp**:
  1. Dữ liệu đầu vào **nguyên bản** (sau chuẩn hóa).
  2. Dữ liệu đầu vào **giảm chiều về còn đúng $\approx 1/3$ số chiều ban đầu** (ví dụ: từ 87 đặc trưng giảm còn 29 chiều).
- Đưa ra kết quả định lượng (`MAE`, `RMSE`, `MSE`, $R^2$), so sánh và giải thích tại sao lại thu được kết quả như vậy (mối liên hệ giữa siêu phẳng tuyến tính/phi tuyến của bộ phân loại gốc với khả năng xấp xỉ của mô hình hồi quy khi giữ nguyên chiều vs. nén còn $1/3$ chiều).

---

## 3. Yêu Cầu Mốc Bài Thi Giữa Kỳ (Midterm Milestone)

Trước thời điểm kiểm tra tiến độ giữa kỳ, nhóm bắt buộc hoàn thành:
- [ ] **(a)** Có đầy đủ khung tài liệu, hướng dẫn dữ liệu và cấu trúc dự án như yêu cầu ở Phần 1.
- [ ] **(b)** Chốt xong bộ dữ liệu và **hoàn thành trọn vẹn phần Tiền xử lý dữ liệu (Mục 2.1)**.
- [ ] **(c)** Hoàn thành phần **Giảm chiều & Trực quan hóa dữ liệu (Mục 2.2)** và thực hiện xong **ít nhất 02 mô hình Phân loại (Mục 2.4)**.

---

## 4. Danh Mục Mô Hình Đã Chốt Cho Dự Án (Phương Án 3 – Giải Thích & Thực Tế)

| Giai đoạn | Mô hình đã chốt | Vai trò & Ý nghĩa đối với bài toán Phishing |
| :--- | :--- | :--- |
| **Giảm chiều (2.2)** | `PCA`, `Factor Analysis` *(+ `t-SNE` 2D)* | So sánh tối đa hóa phương sai (PCA) với mô hình nhân tố ẩn (Factor Analysis); `t-SNE` trực quan hóa cụm 2D. |
| **Phân cụm (2.3)** | `K-Means`, `DBSCAN` | Phân cụm chuẩn theo tâm (K-Means) và phát hiện URL bất thường/ngoại lai theo mật độ (DBSCAN). |
| **Phân loại (2.4a,b)** | **N1**: `Gaussian Naïve Bayes`, `Decision Tree`<br>**N2**: `Logistic Regression`<br>**N3**: `SVM (Kernel RBF)` | Phủ đủ 3 nhóm, đối chiếu Sinh vs. Phân biệt & Tuyến tính vs. Phi tuyến; `Decision Tree` dễ giải thích luật & cắt tỉa chống Overfit; `Logistic` tối ưu tốc độ trên trình duyệt; `SVM RBF` đạt độ chính xác cao trên tường lửa. |
| **Hồi quy (2.4c)** | Nguồn: `decision_function` của `SVM RBF`<br>Mô hình: `Ridge Regression`, `K-NN Regressor` | So sánh hồi quy tuyến tính (L2) và phi tuyến trên dữ liệu gốc vs. dữ liệu giảm còn `1/3` số chiều. |

