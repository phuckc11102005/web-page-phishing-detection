<!-- COVER_START -->
# ĐẠI HỌC QUỐC GIA HÀ NỘI
## TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN

![Logo Trường Đại học Khoa học Tự nhiên](assets/logo_hus.png)

### BÁO CÁO GIỮA KỲ BÀI TẬP LỚN HỌC PHẦN HỌC MÁY

# NGHIÊN CỨU VÀ XÂY DỰNG HỆ THỐNG TỰ ĐỘNG NHẬN DIỆN SỚM TRANG WEB LỪA ĐẢO (WEB PAGE PHISHING DETECTION)

- **Nhóm thực hiện:** Nhóm 22
  - Phạm Minh Phúc – MSSV: 23001915 *(Trưởng nhóm)*
  - Nguyễn Cảnh Trọng – MSSV: 24002095
  - Phan Văn Thái – MSSV: 24002083
- **Khoa:** Toán – Cơ – Tin học – Trường Đại học Khoa học Tự nhiên
- **Hà Nội, 2026**
<!-- COVER_END -->

<!-- PAGE_BREAK -->

# TÓM TẮT

Báo cáo trình bày quá trình nghiên cứu, thiết kế và thực nghiệm hệ thống học máy tự động nhận diện sớm các trang web lừa đảo (Web Page Phishing Detection), định hướng tích hợp vào trình duyệt người dùng và tường lửa doanh nghiệp. Nghiên cứu được triển khai trên bộ dữ liệu chuẩn mực của Hannousse và Yahiouche gồm 11.430 trang web (cân bằng hoàn hảo 50% hợp pháp và 50% lừa đảo) với 87 đặc trưng thuộc ba nhóm: cấu trúc URL, nội dung HTML/DOM và tín hiệu uy tín bên ngoài. Quy trình thực nghiệm tuân thủ nghiêm ngặt nguyên tắc chống rò rỉ dữ liệu qua ba tỷ lệ chia phân tầng (4:1, 7:3, 6:4). Sau làm sạch và chuẩn hóa Z-score, dữ liệu còn 11.429 mẫu và 81 đặc trưng hoạt động. Phân tích giảm chiều cho thấy PCA vượt trội Factor Analysis về sai số tái tạo và tốc độ (giữ 66,22% phương sai tại mốc 1/3 chiều với 27 thành phần và 90,34% tại 52 thành phần), trong khi t-SNE bộc lộ rõ cấu trúc tiểu cụm phi tuyến. Ở bài toán phân cụm không giám sát, DBSCAN trên không gian PCA 6 chiều cô lập được 807 URL ngoại lai với tỷ lệ lừa đảo tới 94,80%. Ở bài toán phân loại có giám sát gồm 03 nhóm mô hình (Gaussian Naïve Bayes, Cây quyết định, Hồi quy Logistic và SVM hạt nhân RBF), mô hình SVM RBF (C = 10) đạt hiệu năng cao nhất với độ chính xác 96,33%, F1 = 0,9632, độ nhạy 96,24%, tỷ lệ cảnh báo nhầm 3,59% và ROC-AUC = 0,9895. Ở bài toán hồi quy chuyển đổi từ hàm quyết định SVM, K-NN Regressor trên dữ liệu nén 1/3 chiều đạt hệ số xác định R² = 0,9062, vượt trội Ridge Regression (0,7164) và tăng tốc suy luận 1,6 lần. Từ đó, nhóm đề xuất kiến trúc phòng thủ lai hai tầng cân bằng tối ưu giữa tốc độ và độ chính xác.

**Từ khóa:** Học máy, Phát hiện trang web lừa đảo, Phishing, Giảm chiều dữ liệu, PCA, Phân cụm DBSCAN, SVM hạt nhân RBF, Hiệu chỉnh chống quá khớp, Kiến trúc phòng thủ hai tầng.

<!-- PAGE_BREAK -->

# MỤC LỤC

*(Mục lục tự động kèm số trang chính xác được sinh đồng bộ trong bản PDF.)*

# DANH MỤC CÁC TỪ VIẾT TẮT

| Từ viết tắt | Giải thích |
| :--- | :--- |
| ARI | Adjusted Rand Index – Chỉ số Rand hiệu chỉnh |
| AUC | Area Under the Curve – Diện tích dưới đường cong |
| CART | Classification and Regression Trees – Cây phân loại và hồi quy |
| DBI | Davies–Bouldin Index – Chỉ số Davies–Bouldin |
| DBSCAN | Density-Based Spatial Clustering of Applications with Noise |
| DOM | Document Object Model – Mô hình đối tượng tài liệu |
| FA | Factor Analysis – Phân tích nhân tố |
| FN / FP | False Negative (Bỏ sót) / False Positive (Cảnh báo nhầm) |
| FPR | False Positive Rate – Tỷ lệ cảnh báo nhầm |
| GNB | Gaussian Naïve Bayes – Phân loại Bayes ngây thơ chuẩn |
| HTML | HyperText Markup Language – Ngôn ngữ đánh dấu siêu văn bản |
| K-NN | K-Nearest Neighbors – K lân cận gần nhất |
| MAE / MSE | Mean Absolute Error / Mean Squared Error |
| ML | Machine Learning – Học máy |
| NMI | Normalized Mutual Information – Thông tin tương hỗ chuẩn hóa |
| PCA | Principal Component Analysis – Phân tích thành phần chính |
| PR | Precision–Recall – Độ chính xác và Độ nhạy |
| RBF | Radial Basis Function – Hàm cơ sở bán kính |
| RMSE | Root Mean Square Error – Sai số toàn phương trung bình |
| ROC | Receiver Operating Characteristic – Đường cong đặc trưng hoạt động |
| SVM | Support Vector Machine – Máy véc-tơ hỗ trợ |
| t-SNE | t-Distributed Stochastic Neighbor Embedding |
| URL | Uniform Resource Locator – Định vị tài nguyên thống nhất |
| WHOIS | Giao thức truy vấn thông tin đăng ký tên miền |

<!-- PAGE_BREAK -->

# MỞ ĐẦU

## 1. Tính cấp thiết của đề tài

Tấn công lừa đảo trực tuyến (Phishing) — dựng trang web giả mạo ngân hàng, cổng thanh toán điện tử hoặc trang đăng nhập nội bộ để đánh cắp thông tin xác thực — đang là một trong những mối đe dọa an ninh mạng phổ biến và gây thiệt hại nặng nề nhất. Các phương pháp phòng thủ truyền thống dựa trên danh sách đen (Blacklist) bộc lộ hạn chế lớn trước chiến dịch lừa đảo tức thời (zero-hour phishing): vòng đời trung bình của một trang lừa đảo chỉ kéo dài vài giờ, khiến danh sách đen thường cập nhật chậm hơn thời điểm người dùng truy cập. Do đó, ứng dụng Học máy (Machine Learning) nhằm tự động khai thác cấu trúc chuỗi URL, đặc điểm mã nguồn HTML/DOM và tín hiệu uy tín tên miền để nhận diện sớm trang độc hại ngay khi vừa xuất hiện là yêu cầu hết sức cấp thiết.

## 2. Mục tiêu nghiên cứu

Đề tài hướng tới nghiên cứu cơ sở lý thuyết, xây dựng quy trình xử lý dữ liệu không rò rỉ và thực nghiệm đánh giá toàn diện hệ thống học máy nhận diện sớm trang web lừa đảo, định hướng tích hợp vào tiện ích trình duyệt và tường lửa doanh nghiệp. Các mục tiêu cụ thể bao gồm:
- Khảo sát, làm sạch, chuẩn hóa dữ liệu và phân tích thống kê bộ dữ liệu Web Page Phishing Detection.
- Triển khai và so sánh các phương pháp giảm chiều dữ liệu (PCA, Factor Analysis, t-SNE) cùng trực quan hóa phân bố lớp.
- Khám phá cấu trúc nội tại của tập dữ liệu bằng phân cụm không giám sát (K-Means, DBSCAN) nhằm phát hiện các cụm URL dị biệt.
- Huấn luyện, hiệu chỉnh chống quá khớp và đối sánh toàn diện 04 mô hình phân loại chủ lực thuộc 03 nhóm phương pháp (Gaussian Naïve Bayes, Cây quyết định, Hồi quy Logistic và SVM hạt nhân RBF) trên nhiều tỷ lệ chia và không gian đặc trưng.
- Chuyển đổi sang bài toán hồi quy trên giá trị hàm quyết định liên tục của SVM và đối chiếu hiệu năng giữa không gian gốc với không gian nén còn 1/3 số chiều.

## 3. Đối tượng, phạm vi nghiên cứu và Phân công nhóm

- **Đối tượng nghiên cứu:** Bộ dữ liệu Web Page Phishing Detection (11.430 mẫu, 89 trường); các thuật toán học không giám sát (PCA, Factor Analysis, t-SNE, K-Means, DBSCAN), học có giám sát phân loại (Gaussian Naïve Bayes, Cây quyết định, Hồi quy Logistic, SVM) và hồi quy (Ridge Regression, K-NN Regressor).
- **Phạm vi và tiến độ giữa kỳ:** Theo yêu cầu mốc giữa kỳ của học phần, nhóm phải hoàn thành khung tài liệu, tiền xử lý dữ liệu, giảm chiều – trực quan hóa và ít nhất 02 mô hình phân loại. Đến thời điểm nộp báo cáo giữa kỳ, nhóm đã hoàn thành vượt tiến độ toàn bộ chuỗi thực nghiệm chuẩn hóa, phân cụm, đủ 03 nhóm mô hình phân loại và bài toán hồi quy mở rộng; giai đoạn cuối kỳ sẽ tập trung tối ưu hóa kiến trúc triển khai thử nghiệm và hoàn thiện tài liệu bảo vệ.

**Bảng 0.1.** *Phân công trách nhiệm học thuật và kỹ thuật giữa 03 thành viên Nhóm 22.*

| Thành viên | Họ tên & MSSV | Nhiệm vụ chính & Mô hình phụ trách |
| :--- | :--- | :--- |
| **Thành viên 1** *(Trưởng nhóm)* | Phạm Minh Phúc – 23001915 | Tiền xử lý dữ liệu, thiết kế quy trình dùng chung; Giảm chiều PCA, Factor Analysis, t-SNE; Phân loại Nhóm 1 (Gaussian Naïve Bayes, Cây quyết định & Cắt tỉa); Quản lý tổng hợp báo cáo. |
| **Thành viên 2** | Nguyễn Cảnh Trọng – 24002095 | Phân cụm không giám sát K-Means, DBSCAN & phân tích URL ngoại lai; Phân loại Nhóm 2 (Hồi quy Logistic hiệu chỉnh L2/L1, phân tích độ nhạy độ dài URL và lỗi dự đoán). |
| **Thành viên 3** | Phan Văn Thái – 24002083 | Phân loại Nhóm 3 (SVM hạt nhân RBF đối chứng SVM tuyến tính, khảo sát lưới siêu tham số & biên quyết định); Hồi quy cầu nối (Ridge, K-NN trên dữ liệu gốc và nén 1/3 chiều); Tổng hợp so sánh 04 mô hình. |

## 4. Phương pháp nghiên cứu

Nghiên cứu kết hợp hai phương pháp: (i) nghiên cứu lý thuyết nhằm hệ thống hóa cơ sở toán học của các thuật toán giảm chiều, phân cụm, phân loại, hiệu chỉnh chống quá khớp và hồi quy; (ii) nghiên cứu thực nghiệm có đối chứng trên cùng hạt giống ngẫu nhiên cố định, tách biệt tuyệt đối tập huấn luyện và tập kiểm định, đánh giá định lượng qua nhiều độ đo (Accuracy, Precision, Recall, F1, FPR, ROC-AUC, Silhouette, DBI, ARI, NMI, RMSE, R² và độ trễ suy luận).

## 5. Bố cục báo cáo

Ngoài phần Mở đầu, Kết luận và Tài liệu tham khảo, báo cáo gồm 03 chương:
- **Chương 1:** Tổng quan bài toán và Cơ sở lý thuyết các phương pháp sử dụng.
- **Chương 2:** Khảo sát, Tiền xử lý, Giảm chiều và Trực quan hóa dữ liệu.
- **Chương 3:** Thực nghiệm Phân cụm, Phân loại, Hồi quy mở rộng và Đánh giá mô hình.

Toàn bộ mã nguồn thực nghiệm không chèn trong báo cáo mà được tổ chức khoa học trong kho mã nguồn và tài liệu hướng dẫn nộp kèm.

<!-- PAGE_BREAK -->

# CHƯƠNG 1. TỔNG QUAN BÀI TOÁN VÀ CƠ SỞ LÝ THUYẾT

## 1.1. Phát biểu bài toán dưới góc độ Học máy

Bài toán phát hiện trang web lừa đảo được mô hình hóa như một bài toán phân loại nhị phân có giám sát kết hợp khai phá dữ liệu không giám sát. Cho tập dữ liệu $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$, trong đó mỗi quan sát $\mathbf{x}_i \in \mathbb{R}^d$ là véc-tơ đặc trưng số trích xuất từ cấu trúc URL, mã nguồn HTML/DOM và tín hiệu bên ngoài (chuỗi URL định danh gốc được tách riêng khỏi ma trận đặc trưng), còn nhãn đầu ra $y_i \in \{0, 1\}$ với $y_i = 0$ biểu thị trang hợp pháp (legitimate) và $y_i = 1$ biểu thị trang lừa đảo (phishing). Mục tiêu là học hàm ánh xạ $h: \mathbb{R}^d \to \{0, 1\}$ (hoặc hàm điểm liên tục $f: \mathbb{R}^d \to \mathbb{R}$) sao cho tối đa hóa khả năng bắt trúng trang lừa đảo (Recall) trong khi giữ tỷ lệ chặn nhầm trang hợp pháp (FPR) ở mức thấp nhất có thể và đảm bảo thời gian suy luận đáp ứng yêu cầu thực tế.

## 1.2. Cơ sở lý thuyết các phương pháp Giảm chiều dữ liệu

1. **Phân tích thành phần chính (PCA):** Tìm ma trận chiếu trực giao $\mathbf{W} \in \mathbb{R}^{d \times k}$ ($\mathbf{W}^\top\mathbf{W}=\mathbf{I}_k$) sao cho phương sai dữ liệu sau phép chiếu đạt cực đại:
   $$\max_{\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k} \mathrm{tr}(\mathbf{W}^\top \mathbf{S} \mathbf{W}), \qquad \mathbf{S} = \frac{1}{n}\mathbf{X}_{\mathrm{train}}^\top \mathbf{X}_{\mathrm{train}}$$
   Nghiệm tối ưu gồm $k$ véc-tơ riêng ứng với $k$ trị riêng lớn nhất $\lambda_1 \ge \dots \ge \lambda_k$ của ma trận hiệp phương sai $\mathbf{S}$, bảo tồn tỷ lệ phương sai giải thích tích lũy $\sum_{j=1}^{k}\lambda_j / \sum_{m=1}^{d}\lambda_m$.
2. **Phân tích nhân tố (Factor Analysis – FA):** Mô hình sinh tuyến tính giả định dữ liệu quan sát được sinh từ $k$ nhân tố ẩn chuẩn hóa $\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_k)$ cộng nhiễu riêng dị phương sai $\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\boldsymbol{\Psi})$ với $\boldsymbol{\Psi}$ là ma trận đường chéo:
   $$\mathbf{x} = \boldsymbol{\mu} + \mathbf{W}\mathbf{z} + \boldsymbol{\epsilon}, \qquad \mathrm{Cov}(\mathbf{x}) = \mathbf{W}\mathbf{W}^\top + \boldsymbol{\Psi}$$
   Các tham số $\mathbf{W}, \boldsymbol{\Psi}$ được ước lượng bằng thuật toán Cực đại hóa Kỳ vọng (EM).
3. **Nhúng lân cận ngẫu nhiên phân phối t (t-SNE):** Phương pháp giảm chiều phi tuyến cực tiểu hóa phân kỳ Kullback–Leibler $\mathrm{KL}(P \| Q)$ giữa phân phối xác suất lân cận Gaussian ở không gian gốc và phân phối Student-$t$ đuôi nặng ở không gian hai chiều [6], chuyên dùng cho trực quan hóa cấu trúc cụm phi tuyến.

## 1.3. Cơ sở lý thuyết Phân cụm không giám sát và Độ đo đánh giá

- **K-Means:** Phân hoạch $n$ quan sát không nhãn thành $k$ cụm $\{C_1, \dots, C_k\}$ nhằm cực tiểu hóa tổng bình phương khoảng cách nội cụm (Inertia):
  $$J = \sum_{m=1}^{k}\sum_{\mathbf{x}_i \in C_m}\|\mathbf{x}_i - \boldsymbol{\mu}_m\|_2^2$$
  Số cụm $k$ được lựa chọn dựa trên phương pháp khuỷu tay (Elbow) và hệ số Silhouette.
- **DBSCAN:** Thuật toán phân cụm theo mật độ dựa trên bán kính lân cận $\varepsilon$ (xác định tại điểm khuỷu đồ thị khoảng cách tới lân cận thứ $k$) và ngưỡng số điểm tối thiểu $m_{\min}$ [4]. Điểm dữ liệu được phân thành điểm lõi, điểm biên và điểm nhiễu/ngoại lai (gán nhãn $-1$), rất phù hợp để phát hiện các URL có cấu trúc dị biệt.
- **Độ đo đánh giá cụm:** Đánh giá nội tại sử dụng hệ số **Silhouette** $s(i) = \frac{b(i)-a(i)}{\max(a(i), b(i))} \in [-1, 1]$ (càng cao càng tốt) và chỉ số **Davies–Bouldin (DBI)** (càng thấp càng tốt). Đánh giá hậu kiểm đối chiếu nhãn thật sử dụng **ARI**, **NMI** và độ tinh khiết **Purity** $= \frac{1}{n}\sum_m \max_j |C_m \cap Y_j|$.

## 1.4. Cơ sở lý thuyết 03 Nhóm mô hình Phân loại có giám sát

Để đảm bảo sự đối chiếu toàn diện giữa tiếp cận **Sinh (Generative) – Phân biệt (Discriminative)** và **Tuyến tính – Phi tuyến**, đề tài sử dụng 04 mô hình đại diện cho cả 03 nhóm chuẩn mực [8]:

- **Nhóm 1 – Gaussian Naïve Bayes (Mô hình sinh):** Giả định các đặc trưng độc lập có điều kiện theo lớp và tuân theo phân phối chuẩn $\mathcal{N}(\mu_{jc}, \tilde{\sigma}_{jc}^2)$ với phương sai làm mượt $\tilde{\sigma}_{jc}^2 = \sigma_{jc}^2 + \varepsilon \max_m \mathrm{Var}(x_m)$:
  $$\hat{y} = \arg\max_{c \in \{0, 1\}} \left[ \ln P(y=c) - \frac{1}{2}\sum_{j=1}^{d}\left(\ln(2\pi\tilde{\sigma}_{jc}^2) + \frac{(x_j - \mu_{jc})^2}{\tilde{\sigma}_{jc}^2}\right) \right]$$
- **Nhóm 1 – Cây quyết định CART (Phân biệt phi tuyến):** Phân hoạch không gian đệ quy theo ngưỡng trục $x_j \le t$ nhằm cực tiểu hóa độ bất thuần Gini $G(D) = 1 - \sum_c p_c^2$ [3]. Quá khớp được kiểm soát bằng tiền cắt tỉa (độ sâu tối đa, số mẫu tối thiểu tại lá) và hậu cắt tỉa theo độ phức tạp chi phí $R_\alpha(T) = R(T) + \alpha |T|$.
- **Nhóm 2 – Hồi quy Logistic (Phân biệt tuyến tính):** Mô hình hóa xác suất hậu nghiệm qua hàm sigmoid $\hat{p}_i = \sigma(\mathbf{w}^\top\mathbf{x}_i + b) = 1/(1+e^{-(\mathbf{w}^\top\mathbf{x}_i + b)})$ và cực tiểu hóa hàm mất mát chéo nhị phân kèm số hạng hiệu chỉnh $L_2$ ($\frac{1}{2}\|\mathbf{w}\|_2^2$) hoặc $L_1$ ($\|\mathbf{w}\|_1$, tạo trọng số thưa):
  $$\mathcal{L}(\mathbf{w}, b) = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \ln \hat{p}_i + (1-y_i)\ln(1-\hat{p}_i)\right] + \frac{1}{nC}\Omega(\mathbf{w})$$
- **Nhóm 3 – Máy véc-tơ hỗ trợ SVM (Phân biệt lề cực đại):** Với nhãn $y_i \in \{-1, +1\}$, SVM biên mềm cực tiểu hóa $\frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_i \xi_i$ thỏa mãn $y_i(\mathbf{w}^\top\phi(\mathbf{x}_i)+b) \ge 1 - \xi_i$ [2]. Qua bài toán đối ngẫu và hạt nhân RBF $K_{\mathrm{RBF}}(\mathbf{x}_i, \mathbf{x}) = \exp(-\gamma\|\mathbf{x}_i - \mathbf{x}\|_2^2)$, hàm quyết định chỉ phụ thuộc tập véc-tơ hỗ trợ ($SV$):
  $$f(\mathbf{x}) = \sum_{i \in SV} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b, \qquad \hat{y}(\mathbf{x}) = \mathrm{sign}(f(\mathbf{x}))$$
  Hệ số $C$ điều tiết độ phạt sai lề, $\gamma$ kiểm soát độ cục bộ hạt nhân; độ phức tạp suy luận là $O(d)$ với SVM tuyến tính và $O(n_{SV}\cdot d)$ với SVM hạt nhân RBF.

## 1.5. Lý thuyết Quá khớp, Hiệu chỉnh và Hồi quy cầu nối

Đánh đổi Độ chệch – Phương sai (Bias–Variance) tạo nên hai thái cực: **chưa khớp (Underfitting)** khi mô hình quá đơn giản hoặc phạt quá nặng, và **quá khớp (Overfitting)** khi hiệu năng tập huấn luyện cao vượt trội tập kiểm định ($\Delta = \mathrm{Train} - \mathrm{Val}$ lớn). Các kỹ thuật hiệu chỉnh (Regularization) giúp cân bằng hai cực này.

Ở bài toán hồi quy mở rộng, biến liên tục $y_{\mathrm{score}, i} = f_{\mathrm{SVM}}(\mathbf{x}_i)$ được xấp xỉ bởi hai mô hình:
1. **Hồi quy Ridge ($L_2$):** Cực tiểu hóa $\sum_i(y_{\mathrm{score}, i} - \mathbf{w}^\top\mathbf{x}_i - b)^2 + \alpha\|\mathbf{w}\|_2^2$ với nghiệm đóng $\hat{\mathbf{w}}_{\mathrm{Ridge}} = (\mathbf{X}^\top\mathbf{X} + \alpha\mathbf{I}_d)^{-1}\mathbf{X}^\top\mathbf{y}_{\mathrm{score}}$ [5].
2. **Hồi quy K-NN:** Nội suy phi tuyến theo $k$ lân cận gần nhất $\mathcal{N}_k(\mathbf{x})$ với trọng số nghịch đảo khoảng cách $w_j = 1/(\|\mathbf{x}-\mathbf{x}_j\|_2 + \epsilon)$:
   $$\hat{y}(\mathbf{x}) = \frac{\sum_{j \in \mathcal{N}_k(\mathbf{x})} w_j \, y_{\mathrm{score}, j}}{\sum_{j \in \mathcal{N}_k(\mathbf{x})} w_j}$$
Chất lượng hồi quy được đo lường bằng sai số tuyệt đối trung bình (MAE), sai số bình phương trung bình (MSE), sai số toàn phương trung bình (RMSE) và hệ số xác định $R^2 = 1 - \mathrm{SSE}/\mathrm{SST}$.

## Kết luận chương

Chương 1 đã phát biểu bài toán phát hiện trang web lừa đảo dưới góc độ học máy và trình bày thống nhất cơ sở toán học của toàn bộ các phương pháp giảm chiều, phân cụm, phân loại 03 nhóm, hiệu chỉnh chống quá khớp và hồi quy cầu nối, làm nền tảng triển khai thực nghiệm ở Chương 2 và Chương 3.

<!-- PAGE_BREAK -->

# CHƯƠNG 2. KHẢO SÁT, TIỀN XỬ LÝ, GIẢM CHIỀU VÀ TRỰC QUAN HÓA DỮ LIỆU

## 2.1. Cấu trúc bộ dữ liệu và Thống kê sơ bộ

Bộ dữ liệu **Web Page Phishing Detection** do Hannousse và Yahiouche công bố [1] gồm **11.430 bản ghi và 89 trường thông tin**: 01 trường chuỗi URL định danh, 01 trường nhãn phân loại cân bằng hoàn hảo (5.715 trang hợp pháp và 5.715 trang lừa đảo, tỷ lệ 50% – 50%), và 87 đặc trưng số chia thành 03 nhóm chính: **nhóm cấu trúc URL (56 đặc trưng)**, **nhóm nội dung HTML/DOM (24 đặc trưng)** và **nhóm tín hiệu uy tín bên ngoài (7 đặc trưng)**.

**Bảng 2.1.** *Thống kê mô tả một số đặc trưng tiêu biểu trên tập dữ liệu sạch (11.429 mẫu).*

| Đặc trưng tiêu biểu | Nhóm | Trung bình | Độ lệch chuẩn | Nhỏ nhất | Trung vị | Lớn nhất | Độ lệch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Độ dài URL | URL | 61,13 | 55,30 | 12,0 | 47,0 | 1.641,0 | +8,08 |
| Tỷ lệ chữ số trong URL | URL | 0,0531 | 0,0894 | 0,0 | 0,0 | 0,7239 | +2,19 |
| Số lượng siêu liên kết | HTML | 87,20 | 166,76 | 0,0 | 34,0 | 4.659,0 | +7,67 |
| Tuổi tên miền (ngày) | External | 4.062,41 | 3.107,89 | -12,0 | 3.993,0 | 12.874,0 | +0,16 |
| Lưu lượng truy cập web | External | 856.831,6 | 1.995.677,0 | 0,0 | 1.652,0 | 10.767.986,0 | +2,78 |
| Lập chỉ mục Google / PageRank | External | 0,53 / 3,19 | 0,50 / 2,54 | 0 / 0 | 1,0 / 3,0 | 1,0 / 10,0 | -0,14 / +0,45 |

Kết quả thống kê (Bảng 2.1) chỉ ra hai đặc thù quan trọng: (i) thang đo giữa các biến chênh lệch tới **8 bậc độ lớn** (từ tỷ lệ chữ số cỡ $10^{-2}$ đến lưu lượng truy cập web hơn $10^7$), bắt buộc phải chuẩn hóa trước khi áp dụng các phương pháp dựa trên khoảng cách hoặc phương sai; (ii) nhiều đặc trưng đếm bị lệch phải rất mạnh (độ dài URL có độ lệch $+8,08$, số siêu liên kết $+7,67$). Phân tích tương quan tuyến tính Pearson với nhãn lừa đảo (Hình 2.1) cho thấy nhóm tín hiệu uy tín và nội dung giữ tương quan mạnh nhất: chưa được Google lập chỉ mục ($r = +0,731$), xếp hạng trang PageRank ($r = -0,511$), sự hiện diện tiền tố www ($r = -0,443$), tỷ lệ chữ số trong URL ($r = +0,356$), tên miền xuất hiện trong tiêu đề ($r = +0,343$) và số siêu liên kết ($r = -0,343$).

![Top 20 đặc trưng tương quan mạnh nhất với nhãn Phishing](../outputs/figures/fig_2_1_top_correlated_features.png)

*Hình 2.1. Hai mươi đặc trưng có hệ số tương quan Pearson mạnh nhất với nhãn lừa đảo.*

## 2.2. Quy trình Làm sạch, Chia phân tầng và Chuẩn hóa dữ liệu

Kiểm định chất lượng dữ liệu ghi nhận không có giá trị khuyết và không có bản ghi trùng lặp toàn dòng. Tuy nhiên, quy trình phát hiện và loại bỏ **01 bản ghi trùng chuỗi URL** nhằm ngăn chặn rò rỉ mẫu giữa tập huấn luyện và tập kiểm định, giữ lại **11.429 trang web sạch**. Cột chuỗi URL định danh được tách riêng khỏi ma trận đầu vào; đồng thời **06 đặc trưng hằng số** (phương sai bằng 0) bị loại bỏ, còn lại **81 đặc trưng hoạt động** (55 URL, 19 HTML/DOM và 7 External).

Đối với các giá trị âm trong nhóm đặc trưng bên ngoài — nổi bật là tuổi tên miền âm (1.837 mẫu, chiếm 16,07%, trong đó tỷ lệ ở trang lừa đảo là 17,39% cao hơn trang hợp pháp 14,75%) và thời hạn đăng ký tên miền âm (0,40%) — nhóm **giữ nguyên giá trị** vì đây là mã hóa có chủ đích của tác giả dữ liệu biểu thị trạng thái không tra cứu được thông tin WHOIS. Nhãn đầu ra được mã hóa nhị phân (hợp pháp = 0, lừa đảo = 1).

**Bảng 2.2.** *Tổng hợp 03 kịch bản chia phân tầng dùng chung (11.429 mẫu sạch, hạt giống ngẫu nhiên 42).*

| Kịch bản chia | Tỷ lệ Train : Val | Số mẫu Train (% Lừa đảo) | Số mẫu Val (% Lừa đảo) | Nguyên tắc chuẩn hóa |
| :--- | :---: | :---: | :---: | :--- |
| Kịch bản 1 (Chuẩn) | 4 : 1 (80% – 20%) | 9.143 (49,99%) | 2.286 (50,00%) | Ước lượng Z-score chỉ trên Train |
| Kịch bản 2 | 7 : 3 (70% – 30%) | 8.000 (50,00%) | 3.429 (49,99%) | Bảo toàn cân bằng lớp 50/50 |
| Kịch bản 3 | 6 : 4 (60% – 40%) | 6.857 (49,99%) | 4.572 (50,00%) | Kiểm chứng độ ổn định khi giảm tập học |

Trên cả ba tỷ lệ chia (Bảng 2.2), bộ chuẩn hóa Z-score chỉ ước lượng kỳ vọng và độ lệch chuẩn trên tập huấn luyện ($\mu = 0,0000$, $\sigma = 1,0001$) rồi áp dụng phép biến đổi sang tập kiểm định ($\mu \in [-0,021; +0,030]$), đảm bảo tuyệt đối nguyên tắc không rò rỉ dữ liệu.

## 2.3. Phân tích Giảm chiều và Trực quan hóa dữ liệu

Các phép biến đổi giảm chiều được huấn luyện độc quyền trên tập huấn luyện đã chuẩn hóa (tỷ lệ 4:1). Phổ phương sai của PCA (Hình 2.2) trải khá đều cho thấy thông tin phân biệt phân tán trên nhiều nhóm thuộc tính: 06 thành phần chính đầu tiên bảo tồn **31,97%** phương sai; mốc **1/3 số chiều ban đầu (27 thành phần)** giữ **66,22%** phương sai; và cần **52 thành phần** (giảm 35,8% số chiều) để đạt ngưỡng bảo tồn trên 90% phương sai (**90,34%**).

![Scree Plot và phương sai giải thích tích lũy PCA](../outputs/figures/fig_2_2_pca_explained_variance.png)

*Hình 2.2. Biểu đồ phương sai 25 thành phần đầu (trái) và đường cong phương sai tích lũy PCA kèm mốc 1/3 chiều (27 thành phần) và 90% (52 thành phần) (phải).*

**Bảng 2.3.** *So sánh định lượng giữa PCA, Factor Analysis và t-SNE (2D) trên kịch bản chia 4:1.*

| Phương pháp | Số chiều | Phương sai giữ lại (%) | Sai số tái tạo Val (MSE) | Tương quan cực đại với nhãn | Silhouette 2D | Thời gian khớp (giây) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA** | 6 / 27 / 52 | **31,97 / 66,22 / 90,34** | **0,620 / 0,322 / 0,102** | **0,4333** | **0,2000** | **0,006 – 0,007** |
| **Factor Analysis** | 6 / 27 | 27,66 / 51,08 | 0,648 / 0,378 | 0,2897 / 0,3986 | 0,0632 | 0,743 – 0,842 |
| **t-SNE (2D)** | 2 | — | — | **0,5976** | **0,2371** | 6,299 |

Trên ma trận biểu đồ phân tán từng cặp của 06 thành phần chính đầu tiên (Hình 2.3), thành phần thứ nhất ($r = +0,433$, phản ánh độ dài URL), thành phần thứ hai ($r = +0,421$, phản ánh độ dài từ) và thành phần thứ tư ($r = +0,345$, tỷ lệ chữ số và xếp hạng trang) cho thấy sự dịch chuyển rõ rệt giữa hai lớp nhưng vẫn tồn tại vùng chồng lấn tại tâm phân bố. So sánh trực tiếp (Bảng 2.3 và Hình 2.4) khẳng định **PCA** vượt trội Factor Analysis cả về khả năng bảo tồn thông tin (sai số tái tạo 0,322 so với 0,378 tại 27 chiều), độ tách lớp 2D (Silhouette 0,200 so với 0,063) lẫn tốc độ tính toán (nhanh hơn trên 100 lần). Ngược lại, **t-SNE 2D** tuy không dùng được để chiếu mẫu mới nhưng đạt mức tách lớp trực quan cao nhất (Silhouette 0,237), làm lộ rõ nhiều **tiểu cụm lừa đảo phi tuyến** — bằng chứng trực tiếp cho thấy các mô hình phân loại phi tuyến sẽ chiếm ưu thế ở Chương 3.

![Biểu đồ phân tán từng cặp PC1 đến PC6](../outputs/figures/fig_2_2_pca_pairplot_pc1_pc6.png)

*Hình 2.3. Biểu đồ phân tán từng cặp 06 thành phần chính đầu tiên (PC1–PC6) trên tập kiểm định 4:1 (2.286 mẫu).*

![So sánh không gian 2D PCA, Factor Analysis và t-SNE](../outputs/figures/fig_2_2_dimred_2d_comparison.png)

*Hình 2.4. Đối sánh trực quan không gian 2D giữa PCA (trái), Factor Analysis (giữa) và t-SNE (phải).*

## Kết luận chương

Chương 2 đã hoàn tất toàn bộ quy trình khảo sát, làm sạch, chuẩn hóa không rò rỉ dữ liệu (11.429 mẫu × 81 đặc trưng hoạt động) và giảm chiều đa phương pháp. Kết quả xác nhận PCA là công cụ giảm chiều tuyến tính hiệu quả nhất, đồng thời hình ảnh trực quan t-SNE chỉ rõ bản chất phi tuyến và đa cụm của dữ liệu lừa đảo.

<!-- PAGE_BREAK -->

# CHƯƠNG 3. THỰC NGHIỆM PHÂN CỤM, PHÂN LOẠI VÀ ĐÁNH GIÁ MÔ HÌNH

## 3.1. Thiết lập kịch bản thực nghiệm

Toàn bộ thực nghiệm được chạy bằng thư viện Scikit-learn [7] trên hạt giống ngẫu nhiên cố định 42, đối chiếu đồng bộ qua **03 tỷ lệ chia (4:1, 7:3, 6:4)** và **04 không gian đặc trưng** (đầy đủ 81 chiều, PCA 90% còn 52 chiều, Factor Analysis 1/3 còn 27 chiều và chỉ dùng 55 đặc trưng URL không tốn độ trễ mạng). Mọi mô hình được ghi nhận đồng thời các chỉ số trên tập huấn luyện, tập kiểm định, chênh lệch quá khớp và thời gian suy luận tính theo micro-giây trên mỗi URL ($\mu\text{s/URL}$).

## 3.2. Thực nghiệm Phân cụm không giám sát (K-Means & DBSCAN)

Sau khi loại bỏ hoàn toàn nhãn lớp và chuỗi URL, hai thuật toán K-Means và DBSCAN được thực nghiệm trên không gian gốc 81 chiều và không gian nén PCA 6 chiều (Bảng 3.1, Hình 3.1 – 3.2).

**Bảng 3.1.** *So sánh hiệu năng phân cụm K-Means và DBSCAN trên không gian gốc 81 chiều và PCA 6 chiều (11.429 mẫu).*

| Thuật toán & Cấu hình | Không gian | Số cụm | Điểm nhiễu (-1) | Silhouette | DBI | ARI | NMI | Purity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| K-Means (k = 2) / (k = 3) | Gốc 81D | 2 / 3 | 0% | 0,328 / 0,065 | 2,80 / 3,45 | 0,056 / 0,253 | 0,156 / 0,236 | 0,619 / 0,784 |
| **K-Means (k = 3 – cấu hình chính)** | **PCA 6D** | **3** | **0%** | **0,2206** | **1,6655** | **0,2544** | **0,2388** | **0,7856** |
| K-Means (k = 5 – phân rã sâu) | PCA 6D | 5 | 0% | 0,2447 | 1,3329 | **0,2853** | **0,2660** | **0,8072** |
| DBSCAN (ε = 2,5; m = 10) | Gốc 81D | 62 | 9.505 (83,2%) | 0,4435 | 0,8400 | 0,0026 | 0,1281 | 0,5926 |
| **DBSCAN (ε = 2,0; m = 20)** | **PCA 6D** | **4** | **807 (7,06%)** | **0,4123** | **0,5549** | 0,0272 | 0,1109 | 0,5945 |

Trên không gian PCA 6 chiều, **K-Means (k = 3)** cải thiện hệ số Silhouette gấp **3,4 lần** (0,065 lên 0,2206) và giảm chỉ số DBI xuống còn một nửa (3,45 xuống 1,6655), đạt độ tinh khiết 78,56% với 03 nhóm hành vi đặc trưng: cụm trang hợp pháp (77,9% hợp pháp), cụm lừa đảo ngụy trang (74,4% lừa đảo) và cụm lừa đảo cực đoan (99,0% lừa đảo). Trong khi đó, lời nguyền số chiều ở không gian 81D khiến DBSCAN đánh dấu nhiễu tới 83,2% dữ liệu; nhưng khi giảm về PCA 6 chiều ($\varepsilon = 2,0$, $m_{\min} = 20$), **DBSCAN** đạt chỉ số nội tại tốt nhất toàn bộ (Silhouette = 0,4123, DBI = 0,5549), tách được **03 cụm vệ tinh (356 mẫu) có tỷ lệ lừa đảo 100%** và đặc biệt cô lập **807 URL ngoại lai (7,06% tập dữ liệu) chứa tới 94,80% trang lừa đảo** (độ dài URL trung bình 168,4 ký tự, 65,6% chứa địa chỉ IP).

![Trực quan hóa kép K-Means trên PCA 2D và t-SNE 2D](../outputs/figures/fig_2_3_clustering_kmeans_color_shape.png)

*Hình 3.1. Trực quan hóa kép K-Means (k = 3, PCA 6D) với màu sắc biểu diễn cụm và hình dạng biểu diễn nhãn thật (hình tròn: hợp pháp; hình tam giác: lừa đảo).*

![Trực quan hóa kép DBSCAN trên PCA 2D và t-SNE 2D](../outputs/figures/fig_2_3_clustering_dbscan_color_shape.png)

*Hình 3.2. Trực quan hóa kép DBSCAN (PCA 6D) làm nổi bật tập ngoại lai (94,8% lừa đảo) và các cụm vệ tinh 100% lừa đảo.*

## 3.3. Thực nghiệm Phân loại có giám sát 03 Nhóm và Đối sánh tổng hợp

### 3.3.1. Nhóm 1: Gaussian Naïve Bayes và Cây quyết định

Kết quả chẩn đoán quá khớp và hiệu chỉnh cho Nhóm 1 (Bảng 3.2, Hình 3.3) cho thấy hai thái cực trái ngược. **Gaussian Naïve Bayes** rơi vào trạng thái **chưa khớp (Underfitting)** do các biến đếm lệch phải mạnh và có tương quan cao vi phạm giả định độc lập phân phối chuẩn (độ nhạy chỉ 52,6% dù ROC-AUC đạt 0,926); việc tăng tham số làm mượt phương sai từ $10^{-9}$ lên $10^{-2}$ giúp nâng F1 kiểm định thêm **+10,3 điểm phần trăm** (0,569 lên 0,672). Ngược lại, **Cây quyết định không cắt tỉa** phát triển tới 20 tầng với 386 lá, quá khớp rõ rệt (Train F1 = 1,0000 so với Val F1 = 0,9346, chênh lệch +0,0654). Áp dụng đồng thời tiền và hậu cắt tỉa ($\alpha = 0,001$) thu gọn cây **15 lần** xuống còn **25 lá**, giảm chênh lệch quá khớp **4,5 lần** còn **+0,0147** và nâng ROC-AUC lên **0,9665** với độ trễ siêu thấp (0,20 – 0,37 $\mu\text{s/URL}$). Ba đặc trưng đóng góp tới 88,9% độ quan trọng Gini là chỉ số lập chỉ mục Google (67,0%), xếp hạng PageRank (11,6%) và số lượng siêu liên kết (10,3%).

**Bảng 3.2.** *Chẩn đoán quá khớp và hiệu chỉnh của Nhóm 1 trên không gian đầy đủ 81 chiều (tỷ lệ 4:1).*

| Mô hình & Cấu hình | Độ sâu / Số lá | Train F1 | Val F1 | Chênh lệch | Val Acc | Recall | FPR | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gaussian NB (Mặc định / Hiệu chỉnh $\varepsilon = 10^{-2}$) | — | 0,558 / 0,660 | 0,569 / **0,672** | -0,010 / -0,012 | 0,691 / 0,743 | 0,407 / 0,526 | 0,025 / 0,040 | 0,926 / 0,926 |
| Cây quyết định (Không cắt tỉa – Quá khớp) | 20 / 386 | 1,0000 | 0,9346 | +0,0654 | 0,9348 | 0,9309 | 0,0612 | 0,9348 |
| Cây quyết định (Tiền cắt tỉa: sâu 10, lá 5) | 10 / 165 | 0,9699 | **0,9392** | +0,0307 | 0,9388 | 0,9361 | 0,0586 | 0,9551 |
| **Cây quyết định (Tiền + Hậu cắt tỉa $\alpha = 0,001$)** | **8 / 25** | 0,9432 | 0,9285 | **+0,0147** | 0,9287 | 0,9256 | 0,0682 | **0,9665** |

![Chẩn đoán Overfitting và Regularization cho Nhóm 1](../outputs/figures/fig_2_4_group1_overfitting_regularization.png)

*Hình 3.3. Đường cong học Train–Val của Cây quyết định theo độ sâu (trái) và ảnh hưởng của tham số làm mượt phương sai ở Gaussian Naïve Bayes (phải).*

### 3.3.2. Nhóm 2: Hồi quy Logistic (Hiệu chỉnh L2/L1 và Độ nhạy độ dài URL)

Khảo sát hệ số hiệu chỉnh $C \in [0,001; 100]$ (Bảng 3.3) xác định **Hồi quy Logistic hiệu chỉnh L2 ($C = 1,0$)** đạt kết quả tối ưu với **Val F1 = 0,9372**, **ROC-AUC = 0,9803**, FPR = 5,86% và độ trễ 0,51 $\mu\text{s/URL}$. Phiên bản **hiệu chỉnh L1 ($C = 0,1$)** tự động triệt tiêu **23/81 đặc trưng (độ thưa 28,4%)** mà vẫn duy trì F1 = 0,9350 và AUC = 0,9802, dung lượng mô hình dưới 1 KB. Phân tích độ nhạy theo độ dài URL cho thấy một phát hiện thực tiễn quan trọng: với **URL dài trên 75 ký tự**, chỉ riêng 55 đặc trưng URL đã đạt **F1 = 0,956 – 0,978**, tương đương bộ đặc trưng đầy đủ; trái lại trên **URL ngắn ($\le 35$ ký tự)**, mô hình chỉ dùng URL giảm mạnh còn F1 = 0,676 và bắt buộc cần bổ sung tín hiệu HTML/External (đẩy F1 lên 0,897). Hình 3.4 minh họa xác suất dự đoán phân tách hai đỉnh sắc nét, song các trường hợp trang đăng nhập chính thống có chuỗi tham số dài vẫn đôi khi bị cảnh báo nhầm do tính cộng tính của siêu phẳng tuyến tính.

**Bảng 3.3.** *Hiệu chỉnh L2/L1 (81 chiều) và phân tích độ nhạy theo độ dài URL của Hồi quy Logistic (tỷ lệ 4:1).*

| Cấu hình / Phân khúc độ dài URL | Biến khác 0 (Độ thưa) | Train F1 | Val F1 | Chênh lệch | Recall | FPR | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hiệu chỉnh L2 (C = 0,001) / L2 (C = 100) | 81/81 (0%) | 0,936 / 0,952 | 0,925 / 0,935 | +0,011 / +0,017 | 0,920 / 0,930 | 0,069 / 0,060 | 0,975 / 0,981 |
| **L2 (C = 1,0 – Tối ưu)** / **L1 (C = 0,1 – Thưa)** | 81 / **58 (28,4%)** | 0,951 / 0,949 | **0,9372** / 0,9350 | **+0,0137** / +0,0140 | **0,934** / 0,932 | **0,059** / 0,061 | 0,980 / 0,980 |
| URL ngắn ($\le 35$ ký tự): Đầy đủ vs. Chỉ URL | 81 vs. 55 | — | **0,8966** vs. 0,6759 | — | 0,839 vs. 0,562 | **0,016** vs. 0,051 | 0,971 vs. 0,900 |
| URL dài (76–120 & >120): Đầy đủ vs. Chỉ URL | 81 vs. 55 | — | **0,965/0,978** vs. **0,956/0,978** | — | 0,963–0,968 | 0,052–0,154 | 0,989 vs. 0,984 |

![Đường cong ROC, PR và phân phối xác suất Logistic Regression](../outputs/figures/fig_2_4_group2_logreg_roc_pr_prob.png)

*Hình 3.4. Đường cong ROC (trái), đường cong Precision–Recall (giữa) và phân phối xác suất dự đoán của Hồi quy Logistic L2 trên 81 đặc trưng (phải).*

### 3.3.3. Nhóm 3: SVM hạt nhân RBF và Đối chứng SVM tuyến tính

Khảo sát lưới siêu tham số $C \in \{0,1; 1; 10; 100\}$ và $\gamma \in \{0,01; \text{scale} \approx 0,0123; 0,1\}$ (Bảng 3.4, Hình 3.5) phân tách rõ 03 chế độ hoạt động: **Chưa khớp** tại $C = 0,1$ (giữ 31,4% véc-tơ hỗ trợ, F1 = 0,9345); **Tối ưu toàn cục** tại **$C = 10, \gamma = \text{scale}$** đạt đỉnh cao nhất toàn dự án (**Accuracy = 96,33%**, **Val F1 = 0,9632**, **Recall = 96,24%**, **FPR = 3,59%**, **ROC-AUC = 0,9895** với chỉ 1.549 véc-tơ hỗ trợ, chiếm 16,94% tập huấn luyện); và **Quá khớp nặng** tại $(C = 100, \gamma = 0,1)$ khi Train F1 chạm 1,0000 nhưng Val F1 tụt về 0,9361 (chênh lệch +0,0639), số véc-tơ hỗ trợ phình lên 5.375 (58,8%) kéo độ trễ suy luận tăng 3,6 lần lên 355,5 $\mu\text{s/URL}$.

**Bảng 3.4.** *Kết quả khảo sát lưới $(C, \gamma)$ của SVM hạt nhân RBF và đối chứng SVM tuyến tính (tỷ lệ 4:1).*

| Cấu hình SVM (Không gian) | Train F1 | Val F1 | Chênh lệch | Recall | FPR | ROC-AUC | Số SV (% Train) | Suy luận ($\mu\text{s}$) | Chẩn đoán |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| SVM tuyến tính (C = 1) – Đầy đủ 81D | 0,9508 | 0,9350 | +0,0158 | 0,9309 | 0,0604 | 0,9805 | *(tuyến tính)* | **0,13** | Đối chứng |
| SVM RBF (C = 0,1, $\gamma$ = scale) – 81D | 0,9461 | 0,9345 | +0,0116 | 0,9423 | 0,0744 | 0,9814 | 2.869 (31,4%) | 190,42 | Chưa khớp |
| **SVM RBF (C = 10, $\gamma$ = scale) – 81D** | **0,9909** | **0,9632** | +0,0277 | **0,9624** | **0,0359** | **0,9895** | **1.549 (16,9%)** | 98,14 | **Tối ưu** |
| SVM RBF (C = 100, $\gamma$ = scale) – 81D | 0,9995 | 0,9568 | +0,0427 | 0,9571 | 0,0437 | 0,9856 | 1.475 (16,1%) | 93,60 | Quá khớp nhẹ |
| SVM RBF (C = 100, $\gamma$ = 0,1) – 81D | 1,0000 | 0,9361 | +0,0639 | 0,9738 | 0,1067 | 0,9846 | 5.375 (58,8%) | 355,45 | Quá khớp nặng |
| SVM tuyến tính vs. **RBF** – Chỉ URL | 0,847 / 0,934 | 0,844 / **0,904** | +0,003 / +0,030 | 0,815 / **0,902** | 0,116 / **0,094** | 0,937 / **0,966** | — / 2.648 (29%) | **0,14** / 164,9 | RBF vượt +6,0% |

![Heatmap và đường cong học C x gamma của SVM RBF](../outputs/figures/fig_2_4_group3_svm_c_gamma_regularization.png)

*Hình 3.5. Bản đồ nhiệt Val F1, khoảng cách quá khớp, đường cong học Train–Val và mối liên hệ giữa tỷ lệ véc-tơ hỗ trợ với độ trễ suy luận của SVM RBF.*

Nhờ biên quyết định phi tuyến, SVM RBF vượt SVM tuyến tính tới **+2,82% F1** trên 81 đặc trưng và **+6,03% F1** trên 55 đặc trưng URL; tỷ lệ mẫu rơi vào dải biên mềm $|f(\mathbf{x})| \le 1$ (Hình 3.6) giảm từ 29,53% xuống còn **16,75%** (hệ số tách Cohen's $d = 3,60$ so với 2,11). Đặc biệt, **80,49% ca cảnh báo nhầm (33/41)** và **65,12% ca bỏ sót (28/43)** đều tập trung trong dải biên $|f(\mathbf{x})| \le 1$, tạo cơ sở toán học tin cậy để tường lửa áp dụng cơ chế chuyển vùng nghi ngờ sang hộp cát phân tích. Tuy nhiên, chi phí suy luận $O(n_{SV}\cdot d)$ làm SVM RBF chậm hơn 200 – 750 lần so với các mô hình tuyến tính và cây quyết định.

![Phân phối hàm quyết định và biên phân tách SVM](../outputs/figures/fig_2_4_group3_svm_decision_margin.png)

*Hình 3.6. Phân phối giá trị hàm quyết định tách theo hai lớp thực tế và dải biên mềm $|f(\mathbf{x})| \le 1$ của SVM RBF 81D, SVM tuyến tính 81D và SVM RBF chỉ dùng URL.*

### 3.3.4. Tổng hợp đối sánh 04 mô hình chủ lực qua 03 tỷ lệ chia

Bảng 3.5 cùng Hình 3.7 – 3.8 tổng hợp kết quả toàn bộ 04 mô hình chủ lực qua đủ 03 tỷ lệ chia (4:1, 7:3, 6:4) và 04 không gian đặc trưng. Thứ hạng sức mạnh hoàn toàn nhất quán (**SVM RBF > Hồi quy Logistic > Cây quyết định >> Gaussian Naïve Bayes**) với độ lệch chuẩn qua 3 tỷ lệ rất nhỏ (0,0011 – 0,0039), khẳng định độ ổn định thống kê cao. Khi giảm chiều bằng PCA 90% (52 chiều), Cây quyết định giảm mạnh -3,5% F1 (do phép xoay trục làm mất ý nghĩa ngưỡng vuông góc trên đặc trưng gốc), trong khi Hồi quy Logistic (-0,7%) và SVM RBF (-0,8%, vẫn đạt 0,9552) gần như bảo toàn sức mạnh. Đường biên Pareto (Hình 3.8) cho thấy hai cực bổ trợ nhau: Cây quyết định / Hồi quy Logistic (0,17 – 0,51 $\mu\text{s/URL}$) phù hợp lọc tức thời tại trình duyệt, còn SVM RBF (F1 = 0,963, FPR = 3,59%) tối ưu cho tường lửa doanh nghiệp.

**Bảng 3.5.** *Tổng hợp đối sánh 04 mô hình chủ lực tại tỷ lệ 4:1 và trung bình $\pm$ độ lệch chuẩn qua 03 tỷ lệ chia (4:1, 7:3, 6:4).*

| Không gian | Nhóm | Mô hình | Cách tiếp cận | Val F1 (4:1) | Chênh lệch | Val Acc | Recall | FPR | ROC-AUC | Val F1 TB ± SD (3 tỷ lệ) | Suy luận ($\mu\text{s}$) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Đầy đủ 81D** | N1 | Gaussian NB | Sinh – Phi tuyến | 0,672 | -0,012 | 0,743 | 0,526 | 0,040 | 0,926 | 0,6719 ± 0,0015 | 1,31 |
| **Đầy đủ 81D** | N1 | Cây quyết định | Phân biệt – Phi tuyến | 0,929 | +0,015 | 0,929 | 0,926 | 0,068 | 0,967 | 0,9295 ± 0,0029 | **0,37** |
| **Đầy đủ 81D** | N2 | Hồi quy Logistic | Phân biệt – Tuyến tính | 0,937 | +0,014 | 0,937 | 0,934 | 0,059 | 0,980 | 0,9407 ± 0,0025 | **0,51** |
| **Đầy đủ 81D** | N3 | **SVM hạt nhân RBF** | Phân biệt – Lề cực đại | **0,963** | +0,028 | **0,963** | **0,962** | **0,036** | **0,990** | **0,9615 ± 0,0016** | 90,64 |
| **PCA 90% (52D)** | N1 | Cây quyết định | Phân biệt – Phi tuyến | 0,894 | +0,030 | 0,894 | 0,892 | 0,104 | 0,941 | 0,8970 ± 0,0039 | **0,17** |
| **PCA 90% (52D)** | N2 | Hồi quy Logistic | Phân biệt – Tuyến tính | 0,930 | +0,016 | 0,930 | 0,933 | 0,073 | 0,978 | 0,9353 ± 0,0039 | **0,42** |
| **PCA 90% (52D)** | N3 | **SVM hạt nhân RBF** | Phân biệt – Lề cực đại | **0,955** | +0,027 | **0,955** | **0,952** | **0,041** | **0,988** | **0,9552 ± 0,0018** | 84,26 |
| **FA 1/3 (27D)** | N3 | **SVM hạt nhân RBF** | Phân biệt – Lề cực đại | **0,951** | +0,029 | **0,951** | **0,951** | **0,050** | **0,985** | **0,9521 ± 0,0011** | 78,77 |
| **Chỉ URL (55D)** | N1 | Cây quyết định | Phân biệt – Phi tuyến | 0,871 | +0,008 | 0,868 | **0,889** | 0,152 | 0,929 | 0,8704 ± 0,0016 | **0,17** |
| **Chỉ URL (55D)** | N2 | Hồi quy Logistic | Phân biệt – Tuyến tính | 0,844 | +0,005 | 0,848 | 0,821 | 0,124 | 0,937 | 0,8493 ± 0,0038 | **0,24** |
| **Chỉ URL (55D)** | N3 | **SVM hạt nhân RBF** | Phân biệt – Lề cực đại | **0,904** | +0,030 | **0,904** | **0,902** | **0,094** | **0,966** | **0,9043 ± 0,0002** | 151,67 |

![So sánh tổng hợp 4 mô hình chủ lực](../outputs/figures/fig_2_4_summary_all_classifiers_f1_auc.png)

*Hình 3.7. Đối sánh tổng hợp 04 mô hình chủ lực về Val F1, ROC-AUC, khoảng cách quá khớp và độ ổn định qua 03 tỷ lệ chia.*

![Đường biên Pareto đánh đổi độ chính xác và tốc độ 2 tầng](../outputs/figures/fig_2_4_summary_accuracy_latency_2tier.png)

*Hình 3.8. Đường biên Pareto giữa độ chính xác F1 và tốc độ suy luận (trái) cùng chỉ số vận hành cho Kiến trúc Lai hai tầng (phải).*

## 3.4. Chuyển đổi sang bài toán Hồi quy trên hàm quyết định SVM RBF

Trên từng phép chia (4:1, 7:3, 6:4), mô hình SVM RBF (chỉ huấn luyện trên tập Train) sinh giá trị liên tục $y_{\mathrm{score}} = f_{\mathrm{SVM}}(\mathbf{x})$ làm nhãn đầu ra mới cho bài toán hồi quy (tuyệt đối không rò rỉ nhãn kiểm định). Hai mô hình **Hồi quy Ridge ($\alpha = 100$)** và **Hồi quy K-NN ($k = 5$, trọng số theo khoảng cách)** được đối sánh trên **dữ liệu gốc 81 chiều** và **dữ liệu PCA nén còn đúng 1/3 số chiều (27 chiều, giữ 66,22% phương sai)** (Bảng 3.6, Hình 3.9 – 3.10).

**Bảng 3.6.** *Kết quả hồi quy xấp xỉ hàm quyết định SVM RBF qua 03 tỷ lệ chia trên không gian gốc 81D và PCA nén 1/3 chiều (27D).*

| Tỷ lệ | Không gian (Phương sai) | Mô hình hồi quy | Train RMSE | Train $R^2$ | Test MAE | Test MSE | Test RMSE | Test $R^2$ | Khớp dấu SVM | Suy luận ($\mu\text{s}$) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4:1** | Gốc 81D (100%) | Ridge ($\alpha = 100$) | 0,8534 | 0,8470 | 0,6826 | 0,8005 | 0,8947 | 0,8290 | 93,09% | 0,24 |
| **4:1** | Gốc 81D (100%) | **K-NN ($k = 5$, khoảng cách)** | 0,0000† | 1,0000† | 0,4617 | 0,4517 | 0,6721 | **0,9035** | 95,54% | 20,98 |
| **4:1** | PCA 1/3 – 27D (66,2%) | Ridge ($\alpha = 100$) | 1,1428 | 0,7256 | 0,8888 | 1,3277 | 1,1523 | 0,7164 | 91,78% | **0,07** |
| **4:1** | PCA 1/3 – 27D (66,2%) | **K-NN ($k = 5$, khoảng cách)** | 0,0000† | 1,0000† | **0,4554** | **0,4391** | **0,6627** | **0,9062** | **95,84%** | 13,15 |
| **7:3** | Gốc 81D vs. **PCA 27D** | Ridge ($\alpha = 100$) | 0,861 / 1,171 | 0,845 / 0,714 | 0,668 / 0,897 | 0,768 / 1,344 | 0,876 / 1,160 | 0,839 / 0,719 | 93,5 / 91,7% | 0,25 / **0,09** |
| **7:3** | Gốc 81D vs. **PCA 27D** | **K-NN ($k = 5$, khoảng cách)** | 0,000† | 1,000† | 0,470 / 0,470 | 0,469 / 0,464 | 0,685 / **0,681** | 0,902 / **0,903** | 95,8 / **96,1%** | 17,8 / 10,6 |
| **6:4** | Gốc 81D vs. **PCA 27D** | Ridge ($\alpha = 100$) | 0,835 / 1,135 | 0,846 / 0,716 | 0,644 / 0,857 | 0,706 / 1,229 | 0,840 / 1,109 | 0,845 / 0,730 | 93,7 / 91,7% | 0,16 / **0,04** |
| **6:4** | Gốc 81D vs. **PCA 27D** | **K-NN ($k = 5$, khoảng cách)** | 0,000† | 1,000† | **0,463** / 0,473 | **0,451** / 0,467 | **0,672** / 0,683 | **0,901** / 0,897 | 95,0 / **95,1%** | 13,9 / 9,2 |

*(Ghi chú (†): K-NN trọng số khoảng cách cho sai số tập huấn luyện bằng 0 vì khoảng cách từ mỗi điểm huấn luyện tới chính nó bằng 0; đối chứng phiên bản trọng số đều đạt Train $R^2 = 0,9287$ và Test $R^2 = 0,8988$, chứng tỏ không quá khớp.)*

![Đối chiếu Predicted vs Actual SVM Decision Score](../outputs/figures/fig_2_4c_predicted_vs_actual_scatter.png)

*Hình 3.9. Biểu đồ phân tán đối chiếu điểm hồi quy dự đoán và giá trị hàm quyết định SVM RBF thực tế trên tỷ lệ 4:1 (dữ liệu gốc 81D so với PCA nén 1/3 còn 27D).*

![So sánh RMSE, R2 và độ nhạy siêu tham số Full vs PCA 1/3](../outputs/figures/fig_2_4c_regression_1_3_dim_comparison.png)

*Hình 3.10. So sánh Test RMSE, Test $R^2$ qua 03 tỷ lệ chia và độ nhạy siêu tham số giữa không gian gốc 81D và PCA 27D.*

**Giải thích bản chất toán học của kết quả:** (1) **Hồi quy K-NN vượt trội hoàn toàn Hồi quy Ridge** ($R^2 \approx 0,906$ so với $0,829$, khớp dấu phân loại SVM đạt 95,8% – 96,1%) bởi vì hàm quyết định $f_{\mathrm{SVM}}(\mathbf{x}) = \sum \alpha_i y_i \exp(-\gamma\|\mathbf{x}-\mathbf{x}_i\|_2^2)+b$ bản chất là mặt cong phi tuyến cục bộ phụ thuộc trực tiếp vào khoảng cách Euclid — trùng khớp thiên kiến quy nạp của K-NN, trong khi Ridge bị ràng buộc bởi siêu phẳng tuyến tính toàn cục; (2) **Phép nén PCA còn 1/3 chiều (81D $\to$ 27D) tạo hai tác động ngược chiều**: Ridge giảm mạnh -0,113 điểm $R^2$ (RMSE tăng 28,8%) do mất 54 chiều trực giao chứa 33,8% phương sai phân biệt, trái lại **K-NN cải thiện nhẹ trên cả tỷ lệ 4:1 ($R^2$: 0,9035 $\to$ 0,9062) và 7:3 (0,9019 $\to$ 0,9029) đồng thời tăng tốc 1,6 lần (21,0 $\to$ 13,2 $\mu\text{s/URL}$)** nhờ loại bỏ nhiễu phương sai nhỏ và giảm nhẹ lời nguyền số chiều cho khoảng cách Euclid.

## Kết luận chương

Chương 3 đã hoàn thiện toàn bộ thực nghiệm từ phân cụm không giám sát, phân loại đa kịch bản trên 03 nhóm mô hình đến hồi quy xấp xỉ hàm quyết định SVM. Kết quả khẳng định SVM hạt nhân RBF dẫn đầu về độ chính xác, Hồi quy Logistic và Cây quyết định dẫn đầu về tốc độ, và K-NN trên không gian PCA nén 1/3 chiều là phương án xấp xỉ phi tuyến nhanh và hiệu quả.

<!-- PAGE_BREAK -->

# KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 1. Kết luận chung

Đến mốc báo cáo giữa kỳ, Nhóm 22 đã hoàn thành trọn vẹn và vượt tiến độ toàn bộ quy trình học máy phát hiện trang web lừa đảo với tính tái lập hoàn toàn và nguyên tắc không rò rỉ dữ liệu:
- Chuẩn hóa bộ dữ liệu còn 11.429 mẫu và 81 đặc trưng hoạt động; chứng minh PCA vượt trội Factor Analysis (bảo tồn 66,22% phương sai tại 1/3 chiều và 90,34% tại 52 chiều).
- Ứng dụng thành công DBSCAN trên không gian PCA 6 chiều để cô lập 807 URL ngoại lai với tỷ lệ lừa đảo lên tới **94,80%**.
- Xác nhận **SVM hạt nhân RBF ($C = 10, \gamma = \text{scale}$)** đạt hiệu năng cao nhất toàn dự án (**Accuracy = 96,33%**, **F1 = 0,9632**, **Recall = 96,24%**, **FPR = 3,59%**, **ROC-AUC = 0,9895**); trong khi **Hồi quy Logistic** (0,24 – 0,51 $\mu\text{s/URL}$) và **Cây quyết định cắt tỉa** (0,17 – 0,37 $\mu\text{s/URL}$) nổi bật về tốc độ suy luận tức thời.
- Giải thích rõ bản chất toán học của bài toán hồi quy chuyển đổi: **K-NN Regressor trên PCA 27 chiều** đạt $R^2 = 0,9062$, khớp dấu 95,84% và nhanh gấp 7,5 lần so với SVM RBF gốc.

## 2. Hạn chế hiện tại và Đề xuất Kiến trúc Phòng thủ Lai hai tầng

Bên cạnh kết quả tích cực, hệ thống còn một số hạn chế: (i) trích xuất đặc trưng bên ngoài (WHOIS, PageRank, lập chỉ mục Google) gây độ trễ mạng 200 – 1.500 ms; (ii) chi phí suy luận SVM RBF tăng tuyến tính theo số véc-tơ hỗ trợ; (iii) các trang hợp pháp lâu năm bị chiếm quyền hoặc URL rút gọn ($\le 35$ ký tự) vẫn gây khó khăn cho đặc trưng tĩnh.

Từ đường biên Pareto và kết quả độ nhạy độ dài URL, nhóm đề xuất **Kiến trúc Phòng thủ Chống Phishing Lai hai tầng** (Bảng 4.1) để tích hợp thực tế vào trình duyệt và tường lửa doanh nghiệp.

**Bảng 4.1.** *Thiết kế Kiến trúc Phòng thủ Chống Phishing Lai hai tầng đề xuất.*

| Tầng phòng thủ | Vị trí triển khai | Đặc trưng đầu vào | Mô hình chủ lực | Cơ chế quyết định & Phân luồng | Hiệu năng & Độ trễ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tầng 1: Lọc sớm siêu nhanh** | Tiện ích trình duyệt / Biên mạng | 55 đặc trưng URL (0 độ trễ mạng) | Hồi quy Logistic (L2/L1) + Cây quyết định + DBSCAN | Xác suất $\ge 0,85$ hoặc URL dài >75 ký tự / dị biệt DBSCAN $\Rightarrow$ Chặn ngay; xác suất $\le 0,15$ thuộc danh sách tin cậy $\Rightarrow$ Cho qua; vùng nghi ngờ $\Rightarrow$ Đẩy Tầng 2. | 0,17 – 0,31 $\mu\text{s/URL}$; URL dài đạt F1 = 0,956 – 0,978; kích thước < 1 KB |
| **Tầng 2: Kiểm tra chuyên sâu** | Tường lửa doanh nghiệp (SWG) | 81 đặc trưng đầy đủ (có bộ nhớ đệm Redis) | SVM hạt nhân RBF (dự phòng: K-NN trên PCA 27D) | $f_{\mathrm{SVM}} > +1 \Rightarrow$ Chặn cứng; $f_{\mathrm{SVM}} < -1 \Rightarrow$ Cho qua; dải biên mềm $\vert f \vert \le 1$ (chứa 80,5% FP & 65,1% FN) $\Rightarrow$ Cảnh báo / Hộp cát. | 90,6 – 98,1 $\mu\text{s/URL}$; Recall = 96,24%, FPR = 3,59%, AUC = 0,9895 |

## 3. Hướng phát triển giai đoạn cuối kỳ và mở rộng

Trong giai đoạn tiếp theo đến cuối kỳ, nhóm sẽ tập trung: (1) xây dựng bản mẫu ứng dụng kiểm tra URL thời gian thực minh họa cơ chế phân tầng; (2) thử nghiệm xấp xỉ hạt nhân (Nyström / Random Fourier Features) và bộ nhớ đệm tra cứu WHOIS/PageRank để giảm độ trễ mạng; (3) mở rộng đối chiếu với nhóm mô hình tăng cường độ dốc (Gradient Boosting) và thiết lập vòng lặp cập nhật dữ liệu chống dịch chuyển khái niệm (concept drift).

<!-- PAGE_BREAK -->

# TÀI LIỆU THAM KHẢO

1. A. Hannousse and S. Yahiouche, “Towards benchmark datasets for machine learning based website phishing detection: An experimental study,” *Engineering Applications of Artificial Intelligence*, vol. 104, Article 104347, 2021.
2. C. Cortes and V. Vapnik, “Support-Vector Networks,” *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.
3. L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Boca Raton, FL: CRC Press, 1984.
4. M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, “A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise,” in *Proc. 2nd Int. Conf. Knowledge Discovery and Data Mining (KDD-96)*, pp. 226–231, 1996.
5. A. E. Hoerl and R. W. Kennard, “Ridge Regression: Biased Estimation for Nonorthogonal Problems,” *Technometrics*, vol. 12, no. 1, pp. 55–67, 1970.
6. L. van der Maaten and G. Hinton, “Visualizing Data using t-SNE,” *Journal of Machine Learning Research*, vol. 9, no. 86, pp. 2579–2605, 2008.
7. F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
8. C. M. Bishop, *Pattern Recognition and Machine Learning*. New York, NY: Springer, 2006.
