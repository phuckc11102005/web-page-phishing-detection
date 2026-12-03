# BẢN NHÁP BÁO CÁO TIỂU LUẬN – PHẦN THÀNH VIÊN 1

> **Phạm vi phụ trách (theo `docs/REPORT_OUTLINE.md`)**:
> - **Chương 3**: Khảo sát, Tiền xử lý, Giảm chiều & Trực quan hóa dữ liệu (Mục 2.1 & 2.2).
> - **Chương 4 (Tiểu mục Nhóm 1)**: Kết quả thực nghiệm, chẩn đoán Overfitting/Regularization, diễn giải và đánh giá triển khai cho `Gaussian Naïve Bayes` và `Decision Tree` (Mục 2.4a, 2.4b).
> - *Lưu ý định dạng khi ghép vào bản Word cuối cùng*: Khổ A4, font **Times New Roman cỡ 13**, căn đều hai bên (Justified), giãn dòng **1.3 – 1.5**. Toàn bộ hình ảnh nhúng từ `../outputs/figures/` đều đạt chuẩn độ phân giải `300 dpi`.

---

# CHƯƠNG 3. KHẢO SÁT, TIỀN XỬ LÝ, GIẢM CHIỀU VÀ TRỰC QUAN HÓA DỮ LIỆU

## 3.1. Mô tả cấu trúc bộ dữ liệu và thống kê sơ bộ

Nghiên cứu sử dụng bộ dữ liệu công khai **Web Page Phishing Detection Dataset** (Hannousse & Yahiouche, 2021; công bố trên Kaggle `shashwatwork/web-page-phishing-detection-dataset`). Dữ liệu gốc (`data/raw/dataset_phishing.csv`) gồm **11.430 bản ghi** tương ứng với các trang web thu thập thực tế và **89 trường dữ liệu** (`74` cột kiểu số nguyên `int64`, `13` cột số thực `float64` và `2` cột chuỗi ký tự `object` là `url` và `status`).

Về mặt ngữ nghĩa an toàn thông tin, 89 trường dữ liệu được tổ chức thành 05 thành phần rõ rệt:
1. **Cột định danh (`url` – 1 trường)**: Địa chỉ URL gốc của trang web. Cột này chỉ phục vụ kiểm tra trùng lặp, phân tích lỗi và minh họa thực tế; **tuyệt đối không đưa vào ma trận đặc trưng $X$** để tránh rò rỉ thông tin định danh.
2. **Nhóm đặc trưng cấu trúc URL (`URL-based` – 56 trường)**: Trích xuất trực tiếp từ chuỗi địa chỉ mà không cần tải nội dung trang (ví dụ: `length_url`, `length_hostname`, `ip`, `nb_dots`, `nb_www`, `nb_qm`, `ratio_digits_url`, `phish_hints`, `suspecious_tld`...). Nhóm này có chi phí tính toán cực thấp, phù hợp cho cơ chế **lọc sớm thời gian thực trên trình duyệt**.
3. **Nhóm đặc trưng nội dung mã nguồn (`HTML/DOM-based` – 24 trường)**: Trích xuất từ cấu trúc DOM và thẻ HTML của trang (ví dụ: `nb_hyperlinks`, `ratio_intHyperlinks`, `login_form`, `iframe`, `empty_title`, `domain_in_title`, `safe_anchor`...).
4. **Nhóm đặc trưng dịch vụ bên ngoài (`External` – 7 trường)**: Thu thập qua truy vấn WHOIS, DNS và công cụ tìm kiếm (`whois_registered_domain`, `domain_registration_length`, `domain_age`, `web_traffic`, `dns_record`, `google_index`, `page_rank`). Nhóm này giàu tín hiệu uy tín tên miền nhưng phát sinh độ trễ mạng khi triển khai thực tế.
5. **Nhãn mục tiêu (`status` – 1 trường)**: Nhãn nhị phân gồm hai lớp `legitimate` (trang hợp pháp) và `phishing` (trang lừa đảo).

Phân phối nhãn trên bộ dữ liệu gốc hoàn toàn cân bằng với **5.715 mẫu `legitimate` (50,00%)** và **5.715 mẫu `phishing` (50,00%)**. Sự cân bằng lý tưởng này giúp các độ đo đánh giá như `Accuracy`, `F1-score` và `ROC-AUC` phản ánh trung thực hiệu năng mô hình mà không bị thiên lệch về lớp đa số (class imbalance).

**Bảng 3.1.** *Thống kê mô tả một số đặc trưng tiêu biểu trước khi chuẩn hóa (`n = 11.429` mẫu sạch).*

| Đặc trưng | Nhóm | Trung bình | Độ lệch chuẩn | Nhỏ nhất | Trung vị | Lớn nhất | Độ lệch (Skewness) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `length_url` | URL | 61,13 | 55,30 | 12,0 | 47,0 | 1.641,0 | +8,08 |
| `length_hostname` | URL | 21,09 | 10,78 | 4,0 | 19,0 | 214,0 | +5,16 |
| `ratio_digits_url` | URL | 0,0531 | 0,0894 | 0,0 | 0,0 | 0,7239 | +2,19 |
| `nb_hyperlinks` | HTML | 87,20 | 166,76 | 0,0 | 34,0 | 4.659,0 | +7,67 |
| `domain_registration_length` | External | 492,56 | 814,80 | -1,0 | 242,0 | 29.829,0 | +9,82 |
| `domain_age` | External | 4.062,41 | 3.107,89 | -12,0 | 3.993,0 | 12.874,0 | +0,16 |
| `web_traffic` | External | 856.831,61 | 1.995.677,00 | 0,0 | 1.652,0 | 10.767.986,0 | +2,78 |
| `google_index` | External | 0,5339 | 0,4989 | 0,0 | 1,0 | 1,0 | -0,14 |
| `page_rank` | External | 3,19 | 2,54 | 0,0 | 3,0 | 10,0 | +0,45 |

Từ Bảng 3.1 rút ra hai đặc tính quan trọng ảnh hưởng trực tiếp tới thiết kế mô hình:
- **Chênh lệch thang đo lên tới 8 bậc độ lớn**: Trong khi các biến tỷ lệ như `ratio_digits_url` nằm trong khoảng $[0; 0,72]$, các biến đếm/xếp hạng như `web_traffic` đạt cực đại tới $10,77 \times 10^6$ ($\sigma \approx 2,00 \times 10^6$) và `domain_age` đạt tới $12.874$ ngày. Nếu không chuẩn hóa thang đo, mọi thuật toán dựa trên phương sai, khoảng cách hoặc lề (`PCA`, `Factor Analysis`, `K-Means`, `DBSCAN`, `SVM`, `Logistic Regression`) sẽ bị chi phối gần như hoàn toàn bởi `web_traffic` và `domain_age`.
- **Phân phối lệch phải mạnh (heavy right-skewness)**: Nhiều đặc trưng đếm ký tự và tín hiệu hiếm có độ lệch rất cao như `path_extension` ($+75,58$), `nb_dollar` ($+55,65$), `punycode` ($+53,43$), `length_url` ($+8,08$) và `nb_hyperlinks` ($+7,67$). Điều này dự báo các mô hình giả định phân phối chuẩn như `Gaussian Naïve Bayes` sẽ gặp thách thức đáng kể.

Khảo sát hệ số tương quan tuyến tính Pearson ($r$) giữa từng đặc trưng với nhãn mã hóa `status` (`phishing = 1`) cho thấy các tín hiệu phân biệt mạnh nhất trải đều cả 3 nhóm (Hình 3.1): `google_index` ($r = +0,731$, trong bộ dữ liệu này giá trị `1` biểu thị trang **chưa được Google lập chỉ mục** — chiếm 84,2% nhóm phishing), `page_rank` ($r = -0,511$), `nb_www` ($r = -0,443$), `ratio_digits_url` ($r = +0,356$), `domain_in_title` ($r = +0,343$), `nb_hyperlinks` ($r = -0,343$), `phish_hints` ($r = +0,335$) và `domain_age` ($r = -0,332$).

![Top 20 đặc trưng tương quan mạnh nhất với nhãn Phishing](../outputs/figures/fig_2_1_top_correlated_features.png)

*Hình 3.1. Top 20 đặc trưng có hệ số tương quan Pearson ($r$) mạnh nhất với nhãn `status` (`phishing = 1`).*

---

## 3.2. Quy trình làm sạch, xử lý dữ liệu đặc biệt, chia mẫu phân tầng và chuẩn hóa (Mục 2.1)

### 3.2.1. Kiểm tra và xử lý dữ liệu lỗi

Quy trình kiểm tra chất lượng dữ liệu được thực thi tự động trong `src/data/preprocess.py` với kết quả tổng hợp tại Bảng 3.2:

**Bảng 3.2.** *Tổng hợp kết quả kiểm tra chất lượng và làm sạch dữ liệu (Mục 2.1).*

| Hạng mục kiểm tra | Kết quả phát hiện | Chiến lược xử lý áp dụng |
| :--- | :--- | :--- |
| Giá trị khuyết (`NaN` / null) | **0** ô khuyết | Không cần nội suy khuyết (`imputation`). |
| Bản ghi trùng lặp hoàn toàn (89 cột) | **0** bản ghi | Không có dòng trùng hoàn toàn. |
| Bản ghi trùng lặp theo cột `url` | **1** bản ghi trùng (2 dòng cùng nhãn `phishing`, thu thập cách nhau 13 ngày) | **Loại bỏ bản ghi trùng (giữ dòng đầu)** nhằm triệt tiêu nguy cơ rò rỉ cùng một URL vào cả tập `train` và `val` $\rightarrow$ còn **11.429** mẫu sạch. |
| Bản ghi trùng vector đặc trưng (87 cột) | **174** bản ghi | **Giữ nguyên** vì đây là các URL khác nhau nhưng ngẫu nhiên có cùng bộ đặc trưng trích xuất. |
| Cột phương sai bằng 0 (constant features) | **6** cột (`nb_or` thuộc URL; `ratio_nullHyperlinks`, `ratio_intRedirection`, `ratio_intErrors`, `submit_email`, `sfh` thuộc HTML) | **Loại bỏ hoàn toàn** vì không mang thông tin phân biệt ($\sigma = 0$), tránh gây suy biến chia cho 0 khi chuẩn hóa và giảm chiều $\rightarrow$ còn **81 đặc trưng hoạt động** (55 URL, 19 HTML, 7 External). |
| Tách cột định danh & mã hóa nhãn | `url` tách riêng; `status` dạng chuỗi | Tách `url` khỏi ma trận $X$; mã hóa nhất quán `legitimate = 0`, `phishing = 1` (`5.715` mẫu lớp 0; `5.714` mẫu lớp 1). |

### 3.2.2. Phân tích và xử lý giá trị đặc biệt (`-1` / âm) trong nhóm External

Kiểm tra toàn bộ 81 đặc trưng cho thấy chỉ có **02 trường thuộc nhóm External** chứa giá trị âm (Hình 3.2):
- `domain_age`: Có **1.837 mẫu (16,07%)** mang giá trị âm, gồm `1.781` mẫu bằng `-1` (mã hóa trạng thái không tra cứu được thông tin WHOIS), `55` mẫu bằng `-2` và `1` mẫu bằng `-12` (lệch múi giờ ngày khởi tạo WHOIS). Đáng chú ý, tỷ lệ xuất hiện giá trị âm ở nhóm `phishing` (**17,39%**) cao hơn so với `legitimate` (**14,75%**).
- `domain_registration_length`: Có **46 mẫu (0,40%)** mang giá trị `-1` (`legitimate`: 0,56%; `phishing`: 0,24%).

**Chiến lược xử lý**: Nhóm **không xóa bỏ** các bản ghi mang giá trị âm (nếu xóa sẽ làm mất tới 16,07% quy mô tập dữ liệu) và cũng không gán thay bằng giá trị trung bình (vì trung bình `domain_age` hợp lệ lên tới ~4.841 ngày, tức hơn 13 năm — việc gán trung bình sẽ ngụy tạo tuổi tên miền cao giả tạo cho các tên miền lừa đảo vừa lập). Thay vào đó, nhóm **giữ nguyên giá trị mã hóa âm** để bảo toàn tín hiệu "không tra cứu được WHOIS", cho phép các mô hình cây quyết định và phi tuyến tự động khai thác ngưỡng phân tách `domain_age < 0`.

![Phân tích giá trị đặc biệt âm trong nhóm External](../outputs/figures/fig_2_1_external_special_values.png)

*Hình 3.2. Tỷ lệ xuất hiện giá trị âm (`-1` / `< 0`) trong hai đặc trưng `domain_registration_length` và `domain_age` theo lớp `legitimate` và `phishing`.*

### 3.2.3. Chia dữ liệu phân tầng dùng chung và chuẩn hóa không rò rỉ (Zero Data Leakage)

Để đảm bảo tính đối sánh công bằng tuyệt đối giữa tất cả thành viên và các nhóm mô hình, dữ liệu sạch (`11.429 × 81`) được chia bằng hàm dùng chung `create_all_splits()` sử dụng lấy mẫu phân tầng `train_test_split(..., stratify=y, random_state=42)` theo 03 tỷ lệ bắt buộc của đề cương:
- **Kịch bản `4:1` (80% – 20%)**: Train `9.143` mẫu (49,99% phishing) – Validation `2.286` mẫu (50,00% phishing).
- **Kịch bản `7:3` (70% – 30%)**: Train `8.000` mẫu (50,00% phishing) – Validation `3.429` mẫu (49,99% phishing).
- **Kịch bản `6:4` (60% – 40%)**: Train `6.857` mẫu (49,99% phishing) – Validation `4.572` mẫu (50,00% phishing).

![Phân phối nhãn và kiểm chứng chia phân tầng 3 tỷ lệ](../outputs/figures/fig_2_1_class_distribution.png)

*Hình 3.3. Phân phối nhãn `status` trên toàn bộ tập sạch và kiểm chứng bảo toàn tỷ lệ lớp qua 3 kịch bản chia phân tầng `4:1`, `7:3`, `6:4`.*

Sau khi tách `Train / Validation`, toàn bộ 81 đặc trưng được chuẩn hóa z-score bằng `StandardScaler`:
$$z_{ij} = \frac{x_{ij} - \mu_{j,\text{train}}}{\sigma_{j,\text{train}}}$$
trong đó $\mu_{j,\text{train}}$ và $\sigma_{j,\text{train}}$ **chỉ được ước lượng (`fit`) duy nhất trên tập `train`**, sau đó mới dùng để biến đổi (`transform`) tập `validation`. Kiểm chứng định lượng trên kịch bản `4:1` (Bảng 3.3 và Hình 3.4) xác nhận toàn bộ đặc trưng trên tập `train` đạt chuẩn $\mu = 0,0000$, $\sigma = 1,0001$, trong khi tập `validation` có trung bình dao động tự nhiên quanh 0 (từ $-0,0208$ đến $+0,0303$) và độ lệch chuẩn quanh 1 (từ $0,8438$ đến $1,0991$) — chứng minh **không tồn tại rò rỉ dữ liệu (Zero Data Leakage)**.

**Bảng 3.3.** *Đối chứng tham số thống kê sau `StandardScaler` trên kịch bản `4:1` (minh họa 05 đặc trưng tiêu biểu).*

| Đặc trưng | Train Mean | Train Std | Val Mean | Val Std |
| :--- | :---: | :---: | :---: | :---: |
| `length_url` | 0,0000 | 1,0001 | +0,0303 | 0,8911 |
| `nb_hyperlinks` | 0,0000 | 1,0001 | -0,0109 | 0,9431 |
| `domain_age` | 0,0000 | 1,0001 | +0,0126 | 1,0172 |
| `web_traffic` | 0,0000 | 1,0001 | -0,0208 | 0,9764 |
| `page_rank` | 0,0000 | 1,0001 | +0,0032 | 1,0091 |

![Hiệu quả chuẩn hóa thang đo bằng StandardScaler](../outputs/figures/fig_2_1_scaling_comparison.png)

*Hình 3.4. So sánh phân bố thang đo trước và sau khi áp dụng `StandardScaler` (fit trên tập Train) cho 05 đặc trưng tiêu biểu.*

---

## 3.3. Phân tích giảm chiều và trực quan hóa dữ liệu (Mục 2.2)

### 3.3.1. Cơ sở lý thuyết ngắn gọn các phương pháp giảm chiều sử dụng

1. **PCA (Principal Component Analysis – Phân tích thành phần chính)**:
   Là phép chiếu tuyến tính không giám sát tìm các trục trực giao $\mathbf{w}_1, \dots, \mathbf{w}_k \in \mathbb{R}^p$ sao cho phương sai của dữ liệu sau chiếu là lớn nhất (tương đương tối thiểu hóa sai số tái tạo bình phương trung bình):
   $$\max_{\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k} \operatorname{tr}(\mathbf{W}^\top \mathbf{S} \mathbf{W}), \quad \mathbf{S} = \frac{1}{n} \mathbf{X}_{\text{train}}^\top \mathbf{X}_{\text{train}}$$
   Nghiệm tối ưu chính là $k$ vector riêng ứng với $k$ trị riêng lớn nhất $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_k$ của ma trận hiệp phương sai $\mathbf{S}$. Tỷ lệ phương sai giải thích của thành phần thứ $j$ là $\lambda_j / \sum_{m=1}^{p} \lambda_m$.
2. **Factor Analysis (Phân tích nhân tố ẩn)**:
   Khác với PCA (nén tổng phương sai gồm cả nhiễu), Factor Analysis giả định dữ liệu quan sát $\mathbf{x} \in \mathbb{R}^p$ được sinh ra bởi $k$ nhân tố ẩn chuẩn hóa $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_k)$ kết hợp ma trận tải nhân tố $\mathbf{W}$ và nhiễu riêng dị phương sai $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Psi})$ ($\boldsymbol{\Psi}$ là ma trận đường chéo):
   $$\mathbf{x} = \boldsymbol{\mu} + \mathbf{W}\mathbf{z} + \boldsymbol{\epsilon} \implies \operatorname{Cov}(\mathbf{x}) = \mathbf{W}\mathbf{W}^\top + \boldsymbol{\Psi}$$
   Mô hình ước lượng $(\mathbf{W}, \boldsymbol{\Psi})$ bằng cực đại hóa hàm hợp lý (Maximum Likelihood / EM), nhờ đó tách biệt được **phương sai chung (communality)** và **nhiễu đặc thù** của từng biến.
3. **t-SNE (t-Distributed Stochastic Neighbor Embedding – Trực quan hóa phi tuyến 2D)**:
   Chuyển đổi khoảng cách Euclidean trong không gian gốc thành xác suất lân cận Gaussian $p_{ij}$ và tìm tọa độ 2D với xác suất phân phối Student-$t$ ($q_{ij}$) bằng cách cực tiểu hóa phân kỳ Kullback–Leibler $\mathrm{KL}(P \,\|\, Q)$. Do t-SNE không xây dựng hàm ánh xạ ngoại suy cho điểm mới nên trong dự án này **chỉ sử dụng cho trực quan hóa phi tuyến 2D**.

### 3.3.2. Phân tích phương sai giải thích của PCA

Toàn bộ các phép giảm chiều trong Mục 2.2 được `fit` trên tập `X_train_scaled` (`9.143 × 81`) của kịch bản `4:1` và đánh giá trên `X_val_scaled` (`2.286 × 81`). Phổ phương sai giải thích của PCA được minh họa tại Hình 3.5 và tổng hợp theo các mốc quan trọng tại Bảng 3.4.

**Bảng 3.4.** *Lượng thông tin bảo tồn (phương sai giải thích tích lũy) của PCA tại các mốc số chiều.*

| Số chiều giữ lại ($k$) | Tỷ lệ giảm chiều | Phương sai thành phần thứ $k$ (%) | Phương sai tích lũy (%) | Ý nghĩa trong quy trình thực nghiệm |
| :---: | :---: | :---: | :---: | :--- |
| **2** | 97,53% | 5,416% | **15,65%** | Trực quan hóa 2D (`PC1`–`PC2`) |
| **4** | 95,06% | 4,569% | **24,96%** | 4 thành phần chính đầu tiên |
| **6** | 92,59% | 3,396% | **31,97%** | 6 thành phần chính đầu tiên (Pairplot `PC1`–`PC6`) |
| **10** | 87,65% | 2,165% | **41,77%** | 10 thành phần chính đầu tiên |
| **20** | 75,31% | 1,331% | **57,33%** | 20 thành phần chính đầu tiên |
| **27** | 66,67% | 1,225% | **66,22%** | **Mốc 1/3 số chiều sạch** (`81 / 3`) cho Mục 2.4(c) |
| **29** | 64,20% | 1,184% | **68,60%** | Mốc ~1/3 của 87 đặc trưng gốc |
| **52** | 35,80% | 0,709% | **90,34%** | **Ngưỡng bảo tồn $\ge 90\%$ phương sai** cho Phân loại 2.4(a) |
| **60** | 25,93% | 0,504% | **95,09%** | Ngưỡng bảo tồn $\ge 95\%$ phương sai |
| **81** | 0,00% | 0,005% | **100,00%** | Toàn bộ không gian đặc trưng sạch |

![Scree Plot và phương sai giải thích tích lũy PCA](../outputs/figures/fig_2_2_pca_explained_variance.png)

*Hình 3.5. Scree Plot cho 25 thành phần chính đầu tiên (trái) và đường cong phương sai giải thích tích lũy của PCA kèm các mốc 1/3 chiều, 90% và 95% (phải).*

Phổ phương sai cho thấy đường cong tích lũy tăng đều thay vì tạo "khuỷu tay gắt" ở vài chiều đầu: `PC1` giải thích `10,24%`, `PC2` giải thích `5,42%`, 6 thành phần đầu đạt `31,97%`, giảm còn `1/3` chiều (`k = 27`) giữ được `66,22%` và cần `k = 52` chiều (giảm `35,8%` số chiều) để đạt ngưỡng bảo tồn $\ge 90\%$ phương sai (`90,34%`). Điều này phản ánh cấu trúc đa dạng của bài toán Phishing: các đặc trưng từ URL, cấu trúc HTML và chỉ số External đóng góp nhiều chiều thông tin tương đối độc lập nhau.

### 3.3.3. Trực quan hóa từng cặp 6 thành phần chính đầu tiên (`PC1` – `PC6`) và tương quan với nhãn `status`

Phân tích hệ số tải (loadings) và tương quan với nhãn `status` của 6 thành phần chính đầu tiên cho thấy:
- **`PC1` (10,24% phương sai, $r = +0,433$)**: Chịu chi phối bởi độ dài và độ phức tạp chuỗi URL (`length_url`, `length_words_raw`, `nb_eq`).
- **`PC2` (5,42% phương sai, $r = +0,421$)**: Đại diện cho độ dài từ trung bình trong URL/tên miền (`avg_words_raw`, `avg_word_host`, `shortest_word_host`).
- **`PC3` (4,74% phương sai, $r = -0,026$)**: Tách biệt nhóm liên kết nội bộ và liên kết ngoại vi trong mã HTML (`ratio_intHyperlinks`, `links_in_tags`, `ratio_extHyperlinks`).
- **`PC4` (4,57% phương sai, $r = +0,345$)**: Kết hợp tỷ lệ chữ số tên miền, tên miền phụ bất thường và uy tín `page_rank`.

Trên biểu đồ phân tán từng cặp 6 thành phần chính đầu tiên (`PC1`–`PC6`, Hình 3.6), đường phân bố mật độ trên đường chéo và các cặp `(PC1, PC2)`, `(PC1, PC4)`, `(PC2, PC4)` thể hiện rõ xu hướng dịch chuyển của các trang `phishing` (màu đỏ) về phía giá trị dương lớn hơn so với `legitimate` (màu xanh dương). Tuy nhiên, do 6 chiều đầu mới bảo tồn `31,97%` phương sai, vùng trung tâm vẫn còn sự chồng lấn giữa hai lớp.

![Biểu đồ phân tán từng cặp PC1 đến PC6](../outputs/figures/fig_2_2_pca_pairplot_pc1_pc6.png)

*Hình 3.6. Biểu đồ phân tán từng cặp của 6 thành phần chính đầu tiên (`PC1`–`PC6`) trên tập Validation (`2.286` mẫu), phân màu theo nhãn `legitimate` (xanh) và `phishing` (đỏ).*

### 3.3.4. So sánh định lượng giữa PCA, Factor Analysis và trực quan hóa 2D (kèm t-SNE)

**Bảng 3.5.** *So sánh định lượng giữa `PCA`, `Factor Analysis` và `t-SNE (2D)` trên tập `split_4_1`.*

| Phương pháp | Số chiều ($k$) | Phương sai giải thích (%) | Train Recon MSE | Val Recon MSE | $\max |r|$ với `status` | Silhouette 2D (nhãn thật) | Thời gian `fit` (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA** | 6 | **31,97%** | **0,6803** | **0,6200** | **0,4333** | **0,2000** | **0,006** |
| **Factor Analysis** | 6 | 27,66% | 0,7092 | 0,6482 | 0,2897 | 0,0632 | 0,842 |
| **PCA** | 27 (1/3 chiều) | **66,22%** | **0,3378** | **0,3215** | **0,4333** | **0,2000** | **0,006** |
| **Factor Analysis** | 27 (1/3 chiều) | 51,08% | 0,4417 | 0,3776 | 0,3986 | 0,0632 | 0,743 |
| **PCA** | 52 ($\ge 90\%$) | **90,34%** | **0,0966** | **0,1020** | **0,4333** | **0,2000** | **0,007** |
| **t-SNE (2D Visual)** | 2 | — | — | — | **0,5976** | **0,2371** | 6,299 |

![So sánh không gian 2D PCA vs Factor Analysis vs t-SNE](../outputs/figures/fig_2_2_dimred_2d_comparison.png)

*Hình 3.7. So sánh trực quan khả năng tách lớp và hình thành cụm trên không gian 2D giữa `PCA`, `Factor Analysis` và `t-SNE` (tập Validation – `2.286` mẫu).*

Từ Bảng 3.5 và Hình 3.7 rút ra các nhận định so sánh cốt lõi:
1. **PCA vượt trội về bảo tồn thông tin và tốc độ**: Nhờ lời giải SVD trực tiếp, PCA chạy nhanh hơn Factor Analysis hơn 100 lần (`0,006s` vs `0,74–0,84s`), đạt sai số tái tạo trên tập kiểm thử thấp hơn ở mọi mốc số chiều (`Val MSE = 0,3215` so với `0,3776` tại $k = 27$) và tạo độ phân tách tuyến tính 2D rõ hơn (`Silhouette = 0,200` vs `0,063`). Do đó, **PCA được lựa chọn làm không gian giảm chiều chuẩn** cho các kịch bản Phân loại ($\ge 90\%$ phương sai, $k = 52$) và Hồi quy (1/3 chiều, $k = 27$).
2. **Factor Analysis mạnh về diễn giải cấu trúc nhân tố ẩn**: Dù bảo tồn tổng phương sai thấp hơn và 2 nhân tố đầu (`FA1`, `FA2`) bị chi phối bởi nhóm biến rời rạc độ dài từ URL (tạo các dải sọc trên Hình 3.7 giữa), Factor Analysis gom các biến cộng tuyến rất rõ nghĩa — điển hình như `FA5` gom toàn bộ tỷ lệ liên kết HTML (`ratio_intHyperlinks`, `links_in_tags`, `ratio_extHyperlinks`) và `FA7` gom uy tín tên miền (`page_rank`, `empty_title`, tương quan mạnh $r = +0,453$ với `status`).
3. **t-SNE 2D khẳng định bản chất phi tuyến và cụm cục bộ của dữ liệu Phishing**: Không gian 2D của `t-SNE` đạt độ tách lớp cao nhất (`Silhouette = 0,237`, $\max|r| = 0,598$), phân tách rõ hai mảng `legitimate` (bên trái) và `phishing` (bên phải), đồng thời làm lộ rõ nhiều **tiểu cụm (micro-clusters) phishing** nằm tách biệt ở vùng rìa (tương ứng các chiến dịch hoặc bộ khung trang giả mạo có mẫu URL/HTML lặp lại). Kết quả trực quan này là cơ sở quan trọng ủng hộ việc áp dụng các mô hình **phi tuyến** (`Decision Tree`, `SVM RBF`) và **phân cụm mật độ** (`DBSCAN`) trong Chương 4.

---

# CHƯƠNG 4. THỰC NGHIỆM, ĐÁNH GIÁ VÀ SO SÁNH MÔ HÌNH *(TIỂU MỤC NHÓM 1 – THÀNH VIÊN 1)*

## 4.1. Cơ sở lý thuyết ngắn gọn các mô hình Phân loại Nhóm 1

1. **Gaussian Naïve Bayes (Mô hình Sinh – Generative)**:
   Áp dụng định lý Bayes với giả định các đặc trưng $x_1, \dots, x_p$ **độc lập có điều kiện** khi biết nhãn lớp $y \in \{0, 1\}$, và mỗi đặc trưng tuân theo phân phối chuẩn $P(x_j \mid y = c) = \mathcal{N}(x_j; \mu_{jc}, \sigma_{jc}^2)$:
   $$\hat{y} = \arg\max_{c \in \{0, 1\}} \left[ \ln P(y = c) - \frac{1}{2} \sum_{j=1}^{p} \left( \ln(2\pi \tilde{\sigma}_{jc}^2) + \frac{(x_j - \mu_{jc})^2}{\tilde{\sigma}_{jc}^2} \right) \right]$$
   trong đó $\tilde{\sigma}_{jc}^2 = \sigma_{jc}^2 + \varepsilon \cdot \max_m \operatorname{Var}(x_m)$ sử dụng siêu tham số hiệu chỉnh **`var_smoothing`** ($\varepsilon$) để tránh phương sai nội lớp tiến về 0 gây tràn số log-likelihood.
2. **Decision Tree – Cây quyết định CART (Phi tuyến, dễ giải thích)**:
   Phân hoạch đệ quy không gian đặc trưng bằng các ngưỡng trục $x_j \le t$ sao cho cực tiểu hóa **độ hỗn tạp Gini (Gini Impurity)** sau phân tách:
   $$G(D) = 1 - \sum_{c \in \{0, 1\}} p_c^2, \qquad \Delta G = G(D) - \frac{|D_L|}{|D|} G(D_L) - \frac{|D_R|}{|D|} G(D_R)$$
   Để chống Overfitting, mô hình kết hợp **tiền cắt tỉa (pre-pruning)** qua `max_depth`, `min_samples_leaf` và **hậu cắt tỉa theo chi phí – độ phức tạp (Cost-Complexity Pruning)** tối thiểu hóa hàm mục tiêu:
   $$R_\alpha(T) = R(T) + \alpha |T|$$
   với $|T|$ là số nút lá và $\alpha =$ `ccp_alpha` kiểm soát mức phạt độ phức tạp cây.

---

## 4.3. Kết quả thực nghiệm Phân loại Nhóm 1 (`Gaussian Naïve Bayes` & `Decision Tree`)

### 4.3.1. So sánh đa kịch bản (Không gian đặc trưng & 03 tỷ lệ chia mẫu)

Toàn bộ thực nghiệm Nhóm 1 được chạy tái lập qua `scripts/run_pipeline.py --stage classify` trên cùng 03 tập chia phân tầng (`4:1`, `7:3`, `6:4`) và 04 không gian đặc trưng (`Full_Raw_Scaled`, `URL_Only_Scaled`, `PCA_90pct`, `FactorAnalysis_1_3`), đảm bảo mọi phép chuẩn hóa và giảm chiều đều chỉ `fit` trên tập `train`.

**Bảng 4.1.** *Kết quả phân loại Nhóm 1 trên 04 không gian đặc trưng (kịch bản chuẩn `4:1` – 80% Train / 20% Validation).*

| Không gian đặc trưng | Số chiều | Mô hình | Train F1 | Val F1 | Gap (Tr−Val) | Val Acc | Val Recall | Val FPR | Val AUC | Tốc độ ($\mu s$/URL) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (URL+HTML+Ext)** | 81 | `GaussianNB (Default, 1e-9)` | 0,5583 | 0,5685 | -0,0101 | 0,6912 | 0,4068 | **0,0245** | 0,9264 | 1,52 |
| **Full (URL+HTML+Ext)** | 81 | `GaussianNB (Tuned, 1e-2)` | 0,6600 | 0,6715 | -0,0115 | 0,7428 | 0,5258 | 0,0402 | 0,9260 | 1,76 |
| **Full (URL+HTML+Ext)** | 81 | `DecisionTree (Unpruned)` | 1,0000 | **0,9346** | +0,0654 | 0,9348 | 0,9309 | 0,0612 | 0,9348 | 0,27 |
| **Full (URL+HTML+Ext)** | 81 | `DecisionTree (Pruned)` | 0,9432 | 0,9285 | **+0,0147** | 0,9287 | 0,9256 | 0,0682 | **0,9665** | **0,20** |
| **URL-Only (phát hiện sớm)** | 55 | `GaussianNB (Tuned, 1e-2)` | 0,6315 | 0,6357 | -0,0042 | 0,7222 | 0,4847 | 0,0402 | 0,8666 | 0,95 |
| **URL-Only (phát hiện sớm)** | 55 | `DecisionTree (Pruned)` | 0,8785 | **0,8710** | **+0,0076** | 0,8683 | 0,8889 | 0,1522 | **0,9293** | 0,22 |
| **PCA ($\ge 90\%$ var)** | 52 | `GaussianNB (Default, 1e-9)` | 0,6260 | 0,6361 | -0,0101 | 0,7122 | 0,5031 | 0,0787 | 0,8725 | 0,61 |
| **PCA ($\ge 90\%$ var)** | 52 | `DecisionTree (Pruned)` | 0,9238 | **0,8935** | +0,0304 | 0,8937 | 0,8915 | 0,1041 | **0,9407** | 0,20 |
| **Factor Analysis (1/3)** | 27 | `GaussianNB (Default, 1e-9)` | 0,6554 | 0,6737 | -0,0183 | 0,7288 | 0,5599 | 0,1024 | 0,8615 | 0,29 |
| **Factor Analysis (1/3)** | 27 | `DecisionTree (Pruned)` | 0,9189 | **0,9023** | **+0,0167** | 0,9020 | 0,9046 | 0,1006 | **0,9352** | 0,29 |

**Bảng 4.2.** *Kiểm chứng độ ổn định qua 03 tỷ lệ chia mẫu `4:1`, `7:3`, `6:4` (Không gian Full Features – 81 đặc trưng).*

| Tỷ lệ chia | Mô hình | Train F1 | Val F1 | Gap (Tr−Val) | Val Accuracy | Val Recall | Val FPR | Val ROC-AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4:1** (80–20) | `GaussianNB (Tuned, 1e-2)` | 0,6600 | 0,6715 | -0,0115 | 0,7428 | 0,5258 | 0,0402 | 0,9260 |
| **4:1** (80–20) | `DecisionTree (Unpruned)` | 1,0000 | 0,9346 | +0,0654 | 0,9348 | 0,9309 | 0,0612 | 0,9348 |
| **4:1** (80–20) | `DecisionTree (Pruned)` | 0,9432 | 0,9285 | **+0,0147** | 0,9287 | 0,9256 | 0,0682 | **0,9665** |
| **7:3** (70–30) | `GaussianNB (Tuned, 1e-2)` | 0,6531 | 0,6739 | -0,0208 | 0,7451 | 0,5268 | 0,0367 | 0,9289 |
| **7:3** (70–30) | `DecisionTree (Unpruned)` | 1,0000 | 0,9384 | +0,0616 | 0,9385 | 0,9370 | 0,0601 | 0,9385 |
| **7:3** (70–30) | `DecisionTree (Pruned)` | 0,9429 | 0,9265 | **+0,0164** | 0,9265 | 0,9265 | 0,0735 | **0,9649** |
| **6:4** (60–40) | `GaussianNB (Tuned, 1e-2)` | 0,6586 | 0,6702 | -0,0116 | 0,7410 | 0,5262 | 0,0442 | 0,9255 |
| **6:4** (60–40) | `DecisionTree (Unpruned)` | 1,0000 | 0,9306 | +0,0694 | 0,9309 | 0,9274 | 0,0656 | 0,9309 |
| **6:4** (60–40) | `DecisionTree (Pruned)` | 0,9469 | **0,9335** | **+0,0134** | **0,9333** | **0,9361** | 0,0696 | **0,9651** |

Từ Bảng 4.1 và 4.2 rút ra các phát hiện nổi bật:
- **Tác động của giảm chiều đối với hai mô hình có hướng ngược nhau**:
  - Với **`GaussianNB (Default)`**, việc giảm chiều khử tương quan bằng `PCA` (52 chiều) và `Factor Analysis` (27 chiều) giúp **`Val F1` tăng mạnh từ `0,5685` lên `0,6361` (+6,76%) và `0,6737` (+10,52%)** do các thành phần mới gần trực giao hơn, giảm vi phạm giả định độc lập điều kiện.
  - Ngược lại, với **`Decision Tree`**, dữ liệu gốc (`Full_Raw_Scaled`, `Val F1 = 0,9285`, `AUC = 0,9665`) vượt trội hơn `PCA` (`0,8935`) và `Factor Analysis` (`0,9023`) vì cây quyết định cắt song song theo từng trục tọa độ; các đặc trưng gốc dạng nhị phân/ngưỡng rõ (`google_index`, `page_rank`) bị "trộn tuyến tính" sau PCA khiến cây cần nhiều phép cắt hơn để xấp xỉ cùng một biên quyết định.
- **Độ ổn định trên 3 tỷ lệ chia**: Cả hai mô hình đều ổn định cao khi thay đổi tỷ lệ tập huấn luyện từ 80% xuống 60%. Đặc biệt ở tỷ lệ `6:4` (ít mẫu train hơn), `DecisionTree (Pruned)` **vượt cả `DecisionTree (Unpruned)`** về `Val F1` (`0,9335` vs `0,9306`), `Val Accuracy` (`0,9333` vs `0,9309`) và `Val ROC-AUC` (`0,9651` vs `0,9309`).

### 4.3.2. Chẩn đoán Overfitting và hiệu quả của Regularization

**Bảng 4.3.** *Đối chứng độ phức tạp và khoảng cách Overfitting của `Decision Tree` theo từng mức cắt tỉa (Full Features – `4:1`).*

| Cấu hình cắt tỉa (Regularization) | Độ sâu thực tế | Số nút lá | Train F1 | Val F1 | Gap (Tr−Val) | Val ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Unpruned (Overfit)` | 20 | 386 | 1,0000 | 0,9346 | +0,0654 | 0,9348 |
| `Pre-pruned (max_depth=10)` | 10 | 208 | 0,9814 | 0,9366 | +0,0448 | 0,9290 |
| `Pre-pruned (depth=10, leaf=5)` | 10 | 165 | 0,9699 | **0,9392** | +0,0307 | 0,9551 |
| `Pre + Post Pruned (depth=10, leaf=5, ccp=0.001)` | **8** | **25** | 0,9432 | 0,9285 | **+0,0147** | **0,9665** |
| `Strong Pruned (depth=8, leaf=10, ccp=0.002)` | 8 | 18 | 0,9370 | 0,9250 | +0,0120 | 0,9622 |

![Chẩn đoán Overfitting và Regularization cho Nhóm 1](../outputs/figures/fig_2_4_group1_overfitting_regularization.png)

*Hình 4.1. Đường cong chẩn đoán Overfitting của `Decision Tree` theo `max_depth` (trái) và ảnh hưởng của siêu tham số `var_smoothing` đối với `GaussianNB` (phải) trên kịch bản `4:1`.*

- **Với `Decision Tree`**: Khi không giới hạn độ sâu (`max_depth=None`), cây phình tới **20 tầng và 386 lá**, học thuộc 100% tập huấn luyện (`Train F1 = 1,0000`) nhưng tụt xuống `0,9346` trên Validation (`Gap = +0,0654`). Khi áp dụng cắt tỉa kết hợp (`max_depth=10, min_samples_leaf=5, ccp_alpha=0.001`), số lá giảm **15 lần** (từ `386` xuống chỉ còn `25` lá), khoảng cách Overfit thu hẹp **4,5 lần** (`+0,0654` $\rightarrow$ `+0,0147`), đồng thời **`Val ROC-AUC` tăng mạnh +3,17%** (`0,9348` $\rightarrow$ `0,9665`) do các lá chứa đủ mẫu để ước lượng xác suất hậu nghiệm chính xác thay vì chỉ xuất `0` hoặc `1`.
- **Với `GaussianNB`**: Không bị Overfitting (`Gap` âm nhẹ $-0,011$) mà thiên về **Underfitting** do giả định mô hình quá đơn giản. Tuy nhiên, việc tinh chỉnh `var_smoothing` từ mặc định `1e-9` lên tối ưu **`1e-2`** làm mượt các phương sai nội lớp cực nhỏ, giúp **`Val F1` tăng tới +10,30%** (`0,5685` $\rightarrow$ `0,6715`) và `Recall` tăng từ `40,7%` lên `52,6%` (Hình 4.1 phải).

### 4.3.3. Tương quan Dự đoán – Thực tế, Feature Importance và Luật nhận diện

![Ma trận nhầm lẫn các mô hình Nhóm 1](../outputs/figures/fig_2_4_group1_confusion_matrices.png)

*Hình 4.2. Ma trận nhầm lẫn (Confusion Matrix) trên tập Validation `4:1` (`2.286` mẫu) của `GaussianNB (Tuned)`, `DecisionTree (Unpruned)` và `DecisionTree (Pruned)`.*

![Đường cong ROC-AUC các mô hình Nhóm 1](../outputs/figures/fig_2_4_group1_roc_curves.png)

*Hình 4.3. So sánh đường cong ROC và diện tích AUC của các cấu hình Nhóm 1 trên tập Validation `4:1`.*

![Top 15 đặc trưng quan trọng nhất của Decision Tree](../outputs/figures/fig_2_4_group1_feature_importance.png)

*Hình 4.4. Top 15 đặc trưng có Gini Importance cao nhất của `DecisionTree (Pruned)` phân màu theo 3 nhóm URL / HTML / External.*

Phân tích ma trận nhầm lẫn (Hình 4.2), đường cong ROC (Hình 4.3) và độ quan trọng đặc trưng (Hình 4.4) cho thấy:
- `DecisionTree (Pruned)` bắt trúng **1.058 / 1.143 trang phishing (`Recall = 92,6%`)**, chỉ bỏ lọt `85` ca False Negative (`7,4%`) và báo nhầm `78` ca False Positive (`FPR = 6,8%`).
- `GaussianNB (Tuned)` tuy giữ `FPR` rất thấp (`4,0%`, chỉ báo nhầm `46` trang hợp pháp) nhưng bỏ lọt tới **542 / 1.143 trang phishing (`FNR = 47,4%`)** — mức rủi ro không thể chấp nhận nếu dùng làm lá chắn chính.
- Ba đặc trưng chi phối gần **89% tổng Gini Importance** của cây quyết định gồm: `google_index` (**66,99%**, External), `page_rank` (**11,55%**, External) và `nb_hyperlinks` (**10,33%**, HTML), theo sau là các tín hiệu URL như `nb_www` (`2,35%`), `nb_qm` (`2,05%`) và `phish_hints` (`1,21%`).
- **Luật cây quyết định ngắn gọn (`max_depth=3`, thang đo gốc)** dễ dàng kiểm toán bởi chuyên viên An ninh mạng:
  - *Luật chặn Phishing chính*: Nếu `google_index > 0,50` (chưa được Google lập chỉ mục) **VÀ** `page_rank <= 2,50` $\rightarrow$ **Phishing**; ngay cả khi `page_rank > 2,50` nhưng số siêu liên kết trong trang thấp (`nb_hyperlinks <= 36,50`) $\rightarrow$ vẫn phân loại là **Phishing** (đặc trưng của trang giả mạo đơn lẻ chỉ dựng biểu mẫu đăng nhập).
  - *Luật xác nhận Hợp pháp*: Nếu `google_index <= 0,50` (đã được Google lập chỉ mục) **VÀ** `page_rank > 0,50` $\rightarrow$ **Legitimate**.

### 4.3.4. Giải thích nguyên nhân toán học và Đánh giá triển khai thực tế

1. **Giải thích vì sao `GaussianNB` thấp hơn rõ rệt `Decision Tree`**:
   - *Vi phạm giả định độc lập điều kiện*: Các đặc trưng URL và HTML có tương quan chéo rất mạnh (như `length_url`, `length_words_raw`, `nb_eq`, `nb_slash`). `GaussianNB` nhân dồn các mật độ xác suất như thể các biến độc lập nhau, gây "đếm lặp" bằng chứng và đẩy xác suất hậu nghiệm về hai cực `0` hoặc `1`. Vì vậy, dù thứ hạng xác suất (`ROC-AUC = 0,926`) rất tốt, ngưỡng cắt cố định `0,5` lại gây lệch nghiêm trọng khiến `Recall` chỉ đạt `52,6%`. Điều này được chứng minh thực nghiệm khi khử tương quan bằng `PCA` hoặc `Factor Analysis`, `Val F1` của `GaussianNB (Default)` lập tức tăng từ `0,5685` lên `0,6361` và `0,6737`.
   - *Vi phạm giả định phân phối chuẩn*: Đa số đặc trưng là biến nhị phân (`0/1`), biến đếm rời rạc hoặc lệch phải cực đoan (Bảng 3.1), khiến hàm mật độ Gaussian mô hình hóa kém; trong khi `Decision Tree` là mô hình phi tham số, phân tách trực tiếp theo ngưỡng từng biến và nắm bắt tự nhiên các tương tác phi tuyến (ví dụ `google_index` kết hợp `page_rank` và `nb_hyperlinks`).

2. **Đánh giá mức độ phù hợp khi tích hợp Trình duyệt và Tường lửa doanh nghiệp**:
   - **Tầng 1 – Tiện ích trình duyệt (Lọc sớm theo thời gian thực)**: `DecisionTree (Pruned)` chỉ dùng **nhóm đặc trưng URL (`URL-Only`, 55 biến)** vẫn đạt `Val F1 = 0,8710`, `Recall = 88,9%`, `ROC-AUC = 0,9293` với tốc độ suy luận siêu nhanh **`0,22 µs/URL`** (tương đương ~4,5 triệu URL/giây) và hoàn toàn không tốn độ trễ mạng tải HTML hay tra cứu WHOIS/PageRank. Do `FPR = 15,2%` tương đối cao, mô hình tầng 1 phù hợp đóng vai trò **bộ lọc cảnh báo sớm / định tuyến các URL nghi vấn sang tầng kiểm tra sâu**.
   - **Tầng 2 – Tường lửa doanh nghiệp (Kiểm tra sâu)**: `DecisionTree (Pruned)` trên **Full Features** đạt `Val F1 = 0,9285`, `ROC-AUC = 0,9665`, giảm một nửa tỷ lệ báo động giả (`FPR = 6,8%`) trong khi chỉ cần **25 nút lá** cực gọn nhẹ (`0,20 µs/URL`), dễ dàng chuyển đổi thành bộ luật tường lửa minh bạch và sẽ tiếp tục được đối chiếu với `Logistic Regression` (Nhóm 2) và `SVM RBF` (Nhóm 3) ở các tiểu mục kế tiếp.
