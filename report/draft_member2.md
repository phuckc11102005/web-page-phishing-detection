# BẢN NHÁP BÁO CÁO TIỂU LUẬN – PHẦN THÀNH VIÊN 2

> **Phạm vi phụ trách (theo `docs/REPORT_OUTLINE.md`)**:
> - **Chương 2 (Tiểu mục 2.2 & 2.3 – Nhóm 2)**: Cơ sở lý thuyết ngắn gọn của hai phương pháp phân cụm không giám sát (`K-Means`, `DBSCAN`), hệ thống độ đo đánh giá phân cụm và mô hình phân loại tuyến tính phân biệt `Logistic Regression` (kèm hiệu chỉnh Regularization `L1`/`L2`).
> - **Chương 4 (Tiểu mục 4.2 & phần `Logistic Regression` trong Tiểu mục 4.3)**: Kết quả thực nghiệm, phân tích nguyên nhân toán học – đặc thù dữ liệu và đánh giá tính ứng dụng thực tế cho Mục 2.3 (`K-Means`, `DBSCAN`) và Mục 2.4(a, b) (`Logistic Regression`).
> - *Lưu ý định dạng khi ghép vào bản Word cuối cùng*: Khổ A4, font **Times New Roman cỡ 13**, căn đều hai bên (Justified), giãn dòng **1.3 – 1.5**. Toàn bộ hình ảnh nhúng từ `../outputs/figures/` đều đạt chuẩn độ phân giải `300 dpi`; toàn bộ số liệu trích xuất chính xác từ các bảng trong `../outputs/tables/`.

---

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT CÁC PHƯƠNG PHÁP SỬ DỤNG *(PHẦN THÀNH VIÊN 2)*

## 2.2. Các phương pháp phân cụm không giám sát và độ đo đánh giá cụm

Trong học máy không giám sát (Unsupervised Learning), bài toán phân cụm nhận đầu vào là ma trận đặc trưng $\mathbf{X} = \{\mathbf{x}_1, \dots, \mathbf{x}_n\} \subset \mathbb{R}^d$ **không kèm nhãn mục tiêu** (`status`), nhằm khám phá cấu trúc nhóm tự nhiên và phát hiện các điểm bất thường (outliers). Dự án sử dụng hai đại diện bổ trợ cho nhau: `K-Means` (phân cụm dựa trên tâm) và `DBSCAN` (phân cụm dựa trên mật độ).

### 2.2.1. Thuật toán K-Means

`K-Means` phân hoạch $n$ mẫu dữ liệu vào $k$ cụm rời nhau $\{C_1, C_2, \dots, C_k\}$ sao cho cực tiểu hóa tổng bình phương khoảng cách Euclid nội cụm (Within-Cluster Sum of Squares – **Inertia**):
$$J(\{C_m\}, \{\boldsymbol{\mu}_m\}) = \sum_{m=1}^{k} \sum_{\mathbf{x}_i \in C_m} \|\mathbf{x}_i - \boldsymbol{\mu}_m\|_2^2, \qquad \boldsymbol{\mu}_m = \frac{1}{|C_m|} \sum_{\mathbf{x}_i \in C_m} \mathbf{x}_i$$

Thuật toán sử dụng chiến lược khởi tạo `k-means++` (giảm rủi ro rơi vào cực tiểu cục bộ xấu) và lặp luân phiên hai bước cho tới khi hội tụ:
1. **Bước gán cụm (Assignment)**: Gán mỗi mẫu $\mathbf{x}_i$ vào cụm có tâm gần nhất: $c_i = \arg\min_{m \in \{1,\dots,k\}} \|\mathbf{x}_i - \boldsymbol{\mu}_m\|_2^2$.
2. **Bước cập nhật tâm (Update)**: Tính lại tâm cụm $\boldsymbol{\mu}_m$ bằng trung bình cộng các điểm thuộc cụm $C_m$.

**Đặc tính và lựa chọn $k$**: `K-Means` có độ phức tạp tuyến tính $O(n \cdot k \cdot d \cdot t)$ nên chạy rất nhanh trên tập lớn, song giả định cụm có dạng cầu lồi và nhạy cảm với ngoại lai (vì hàm mục tiêu bình phương khoảng cách). Việc chọn số cụm $k$ cần dựa trên cơ sở định lượng kết hợp **phương pháp khuỷu tay (Elbow Method)** trên đường cong Inertia và hệ số **Silhouette Score**.

### 2.2.2. Thuật toán DBSCAN (Density-Based Spatial Clustering of Applications with Noise)

Khác với `K-Means`, `DBSCAN` không yêu cầu biết trước số cụm $k$, có khả năng phát hiện cụm có hình dạng bất kỳ và đặc biệt **tách riêng các điểm nhiễu/ngoại lai (nhãn `-1`)** — rất phù hợp với mục tiêu nhận diện sớm các URL có cấu trúc dị biệt.

Thuật toán dựa trên hai siêu tham số: bán kính lân cận $\varepsilon > 0$ (`eps`) và ngưỡng số điểm tối thiểu $m_{\min}$ (`min_samples`). Gọi $N_\varepsilon(\mathbf{x}_i) = \{\mathbf{x}_j \in \mathbf{X} : \|\mathbf{x}_i - \mathbf{x}_j\|_2 \le \varepsilon\}$ là tập $\varepsilon$-lân cận của $\mathbf{x}_i$. Mỗi điểm được phân loại thành một trong ba vai trò:
- **Điểm lõi (Core point)**: Thỏa mãn $|N_\varepsilon(\mathbf{x}_i)| \ge m_{\min}$.
- **Điểm biên (Border point)**: Không phải điểm lõi nhưng nằm trong $\varepsilon$-lân cận của ít nhất một điểm lõi.
- **Điểm nhiễu / ngoại lai (Noise / Outlier – cụm `-1`)**: Không phải điểm lõi và cũng không liên thông mật độ với bất kỳ điểm lõi nào.

Các điểm lõi có khoảng cách $\le \varepsilon$ được nối thành cùng một cụm liên thông mật độ. Để chọn siêu tham số $\varepsilon$ một cách khoa học, ta sử dụng **đồ thị $k$-distance** (sắp xếp tăng dần khoảng cách tới láng giềng thứ $m_{\min}$ của mọi điểm) và chọn $\varepsilon$ tại **vùng khuỷu tay (knee)** nơi độ dốc tăng vọt. Do khoảng cách Euclid bị loãng khi số chiều $d$ lớn (*lời nguyền số chiều – curse of dimensionality*), `DBSCAN` nên được vận hành trên không gian giảm chiều `PCA` thay vì trực tiếp trên dữ liệu nhiều chiều gốc.

### 2.2.3. Hệ thống độ đo đánh giá phân cụm

Để đánh giá khách quan cả chất lượng hình học lẫn mức độ tương ứng với nhãn thực tế `status` (chỉ dùng hậu kiểm sau phân cụm), nghiên cứu sử dụng 02 nhóm độ đo:
1. **Độ đo nội tại (Internal Metrics – không dùng nhãn)**:
   - **Silhouette Score** ($s \in [-1; 1]$, càng cao càng tốt): Với mỗi điểm $i$, gọi $a(i)$ là khoảng cách trung bình tới các điểm cùng cụm và $b(i)$ là khoảng cách trung bình nhỏ nhất tới cụm lân cận gần nhất:
     $$s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}, \qquad S = \frac{1}{n} \sum_{i=1}^{n} s(i)$$
   - **Davies-Bouldin Index (DBI)** ($\text{DBI} \ge 0$, càng thấp càng tốt): Đo tỷ lệ trung bình giữa độ phân tán nội cụm $\sigma_m$ và khoảng cách giữa các tâm cụm $d(\boldsymbol{\mu}_m, \boldsymbol{\mu}_l)$:
     $$\text{DBI} = \frac{1}{k} \sum_{m=1}^{k} \max_{l \neq m} \left( \frac{\sigma_m + \sigma_l}{d(\boldsymbol{\mu}_m, \boldsymbol{\mu}_l)} \right)$$
2. **Độ đo đối chiếu nhãn thực tế (External Metrics – hậu kiểm với `status`)**:
   - **Adjusted Rand Index ($\text{ARI} \in [-1; 1]$)**: Đo mức độ đồng thuận giữa phân hoạch cụm và phân hoạch nhãn thật sau khi hiệu chỉnh yếu tố ngẫu nhiên ($\text{ARI} = 0$ tương ứng phân cụm ngẫu nhiên; $\text{ARI} = 1$ tương ứng trùng khớp hoàn toàn).
   - **Normalized Mutual Information ($\text{NMI} \in [0; 1]$)**: Đo lượng thông tin tương hỗ chuẩn hóa $2 I(Y; C) / [H(Y) + H(C)]$ giữa nhãn thực $Y$ và cụm dự đoán $C$.
   - **Homogeneity & Cluster Purity ($\in [0; 1]$)**: Homogeneity đo mức độ mỗi cụm chỉ chứa mẫu thuộc một lớp duy nhất ($1 - H(Y \mid C)/H(Y)$); Cluster Purity đo tỷ lệ mẫu thuộc lớp chiếm đa số trên từng cụm:
     $$\text{Purity}(C, Y) = \frac{1}{n} \sum_{m} \max_{j \in \{0, 1\}} |C_m \cap Y_j|$$

---

## 2.3. Phân loại có giám sát Nhóm 2: Hồi quy Logistic (`Logistic Regression`) và Hiệu chỉnh `L1`/`L2`

`Logistic Regression` là đại diện kinh điển của họ **mô hình phân biệt tuyến tính (Linear Discriminative Model)**. Thay vì ước lượng phân phối đồng thời $P(\mathbf{x}, y)$ như `Gaussian Naïve Bayes`, mô hình ước lượng trực tiếp xác suất hậu nghiệm $P(y = 1 \mid \mathbf{x})$ bằng cách đưa tổ hợp tuyến tính $z = \mathbf{w}^\top \mathbf{x} + b$ qua **hàm kích hoạt Sigmoid**:
$$\hat{p}_i = P(y_i = 1 \mid \mathbf{x}_i; \mathbf{w}, b) = \sigma(\mathbf{w}^\top \mathbf{x}_i + b) = \frac{1}{1 + \exp\big(-(\mathbf{w}^\top \mathbf{x}_i + b)\big)}$$

Từ đây, tỷ số chênh lô-ga-rít (log-odds / logit) là một hàm tuyến tính theo đặc trưng:
$$\ln \frac{\hat{p}_i}{1 - \hat{p}_i} = \mathbf{w}^\top \mathbf{x}_i + b$$
Nhờ đó, trên dữ liệu đã chuẩn hóa z-score, trọng số $w_j$ có ý nghĩa diễn giải trực tiếp: khi đặc trưng $x_j$ tăng thêm $1$ độ lệch chuẩn (giữ nguyên các đặc trưng khác), tỷ số chênh (Odds Ratio) của khả năng trang là `phishing` nhân lên $\text{OR}_j = e^{w_j}$ lần ($w_j > 0$ đẩy về `phishing`; $w_j < 0$ đẩy về `legitimate`). Ranh giới quyết định tại ngưỡng xác suất $\tau = 0,5$ là siêu phẳng tuyến tính $\mathbf{w}^\top \mathbf{x} + b = 0$.

**Hàm mất mát và Hiệu chỉnh (Regularization `L2` và `L1`)**:
Các tham số $(\mathbf{w}, b)$ được ước lượng bằng cực tiểu hóa hàm mất mát **Binary Cross-Entropy (Negative Log-Likelihood)** kết hợp thành phần phạt kiểm soát độ phức tạp trọng số $\Omega(\mathbf{w})$:
$$\mathcal{L}(\mathbf{w}, b) = -\frac{1}{n} \sum_{i=1}^{n} \Big[ y_i \ln \hat{p}_i + (1 - y_i) \ln (1 - \hat{p}_i) \Big] + \frac{1}{n C} \Omega(\mathbf{w})$$
trong đó $C = 1/\lambda > 0$ là siêu tham số nghịch đảo cường độ hiệu chỉnh ($C$ càng nhỏ $\Leftrightarrow$ phạt càng mạnh, giảm phương sai nhưng có nguy cơ Underfitting; $C$ càng lớn $\Leftrightarrow$ phạt yếu, có nguy cơ Overfitting):
- **Chuẩn phạt `L2` (Ridge – $\Omega(\mathbf{w}) = \frac{1}{2}\|\mathbf{w}\|_2^2 = \frac{1}{2}\sum_{j=1}^d w_j^2$)**: Hàm mục tiêu lồi chặt và khả vi trơn (giải nhanh bằng bộ tối ưu chuẩn bậc hai `L-BFGS`). `L2` co nhỏ đều các trọng số và chia sẻ trọng số ổn định giữa các đặc trưng đa cộng tuyến (như nhóm biến độ dài URL), song hiếm khi triệt tiêu trọng số về đúng `0`.
- **Chuẩn phạt `L1` (Lasso – $\Omega(\mathbf{w}) = \|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$)**: Có đạo hàm không trơn tại $w_j = 0$ (giải bằng `liblinear` / Coordinate Descent), tạo ra các góc nhọn trên vùng ràng buộc giúp **ép nhiều trọng số nhiễu/dư thừa về chính xác `0` (sparsity)**. Cơ chế này thực hiện đồng thời phân loại và **chọn lọc đặc trưng tự động**, tạo mô hình gọn nhẹ cho môi trường tài nguyên hạn chế như tiện ích trình duyệt.

---

# CHƯƠNG 4. THỰC NGHIỆM, ĐÁNH GIÁ VÀ SO SÁNH MÔ HÌNH *(PHẦN THÀNH VIÊN 2)*

## 4.2. Thực nghiệm Phân cụm không giám sát (`K-Means` & `DBSCAN` – Mục 2.3)

### 4.2.1. Thiết lập thực nghiệm không giám sát và đối chứng không gian đặc trưng

Toàn bộ thực nghiệm Mục 2.3 được tái lập qua `scripts/run_pipeline.py --stage cluster` trên **11.429 trang web sạch** tái sử dụng trực tiếp từ hàm `prepare_preprocessed_data()` trong `src/data/preprocess.py`. Trước khi đưa vào chuẩn hóa và phân cụm, cột định danh `url` và cột nhãn `status` được **loại bỏ hoàn toàn** khỏi ma trận đầu vào $X \in \mathbb{R}^{11.429 \times 81}$ (được kiểm chứng tự động bằng unit test `test_unsupervised_spaces_exclude_url_and_status`).

Dữ liệu không nhãn được chuẩn hóa bằng `StandardScaler` và đối chiếu trên 04 không gian đặc trưng nhằm đánh giá tác động của giảm chiều `PCA` (từ `src/features/dimensionality_reduction.py`):
1. **Không gian gốc đã chuẩn hóa (`Full_Scaled`)**: $81$ đặc trưng.
2. **`PCA ≥90%` phương sai**: $52$ thành phần chính (bảo tồn `90,34%` phương sai).
3. **`PCA 1/3` số chiều**: $27$ thành phần chính (bảo tồn `66,22%` phương sai).
4. **`PCA` gọn (`6D`)**: $6$ thành phần chính đầu tiên (`PC1`–`PC6`, khớp không gian trực quan hóa ở Mục 2.2, bảo tồn `31,73%` tổng phương sai trên toàn tập) nhằm triệt tiêu hiện tượng loãng khoảng cách trong không gian nhiều chiều.

### 4.2.2. Kết quả `K-Means`: Lựa chọn số cụm $k$ và tác động của giảm chiều PCA

Thuật toán `K-Means` (`k-means++`, `n_init=10`, `random_state=42`) được khảo sát qua dải $k \in \{2, 3, 4, 5, 6\}$ trên cả 04 không gian. Bảng 4.4 và Hình 4.5 tổng hợp toàn bộ chỉ số nội tại và đối chiếu nhãn.

**Bảng 4.4.** *Kết quả khảo sát `K-Means` theo $k \in [2, 6]$ trên không gian gốc đã chuẩn hóa (`81D`) và không gian `PCA 6D` (`n = 11.429`).*

| Không gian | Số cụm ($k$) | Inertia | Giảm Inertia (%) | Silhouette | Davies-Bouldin | ARI | NMI | Homogeneity | Purity | Thời gian (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gốc 81D** | 2 | 867.994,3 | — | **0,3284** | 2,8030 | 0,0561 | 0,1558 | 0,1196 | 0,6185 | 0,197 |
| **Gốc 81D** | **3** | 836.382,0 | **3,64%** | 0,0648 | 3,4468 | 0,2534 | 0,2357 | 0,2747 | 0,7840 | 0,151 |
| **Gốc 81D** | 4 | 809.074,2 | 3,26% | 0,0694 | 2,9419 | 0,2401 | 0,2270 | 0,2710 | 0,7799 | 0,182 |
| **Gốc 81D** | 5 | 787.621,0 | 2,65% | 0,0722 | 2,7691 | 0,1022 | 0,1286 | 0,1772 | 0,6925 | 0,270 |
| **Gốc 81D** | 6 | 769.604,0 | 2,29% | 0,0705 | **2,6266** | **0,2910** | **0,2543** | **0,3548** | **0,8150** | 0,256 |
| **PCA 6D** | 2 | 237.595,4 | — | **0,4646** | 1,4891 | 0,0534 | 0,1526 | 0,1166 | 0,6156 | 0,099 |
| **PCA 6D** | **3** | 206.878,3 | **12,93%** | 0,2206 | 1,6655 | 0,2544 | 0,2388 | 0,2803 | 0,7856 | **0,057** |
| **PCA 6D** | 4 | 181.797,1 | 12,12% | 0,2333 | 1,4195 | 0,2661 | 0,2487 | 0,3004 | 0,7955 | 0,052 |
| **PCA 6D** | **5** | 161.330,4 | 11,26% | 0,2447 | 1,3329 | **0,2853** | **0,2660** | **0,3793** | **0,8072** | 0,069 |
| **PCA 6D** | 6 | 144.702,6 | 10,31% | 0,2538 | **1,2154** | 0,2791 | 0,2594 | 0,3739 | 0,8052 | 0,069 |

*(Lưu ý: Trên `PCA 52D` và `PCA 27D` tại $k=3$, Silhouette tăng dần lần lượt lên `0,0743` và `0,1079`, DBI giảm xuống `3,2170` và `2,6698`, trong khi `Purity` giữ vững `0,7844` và `0,7813`.)*

![Khảo sát chọn số cụm k cho K-Means](../outputs/figures/fig_2_3_kmeans_elbow_silhouette.png)

*Hình 4.5. Đường cong Elbow chuẩn hóa (trái), độ đo nội tại Silhouette Score qua 4 không gian đặc trưng (giữa) và độ tương ứng nhãn thực tế ARI/NMI/Purity theo $k \in [2, 6]$ (phải).*

Phân tích cơ sở định lượng từ Bảng 4.4 và Hình 4.5 cho thấy ba phát hiện khoa học đáng chú ý:
1. **Lý giải nghịch lý tại $k = 2$ và cơ sở chọn $k = 3$**: Dù $k = 2$ đạt `Silhouette` cao nhất trên mọi không gian (`0,3284` trên 81D; `0,4646` trên PCA 6D), nhưng chỉ số đối chiếu nhãn lại rất thấp (`ARI = 0,053 – 0,056`, `Purity ≈ 61,6%`). Nguyên nhân nằm ở hàm mục tiêu bình phương khoảng cách của `K-Means`: tập dữ liệu chứa khoảng `1.360 – 1.398` URL lừa đảo có cấu trúc cực đoan (rất dài, nhiều tham số và chữ số, nằm xa hẳn phần còn lại theo trục `PC1`). Do đó ở $k = 2$, một tâm cụm bị kéo hẳn về nhóm cực đoan này (`98,4% phishing`), để lại cụm còn lại chứa tới `~10.031` mẫu hỗn hợp (`56,8% legitimate / 43,2% phishing`). Khi tăng lên **$k = 3$**, mức giảm tương đối Inertia đạt cực đại (`-12,93%` trên PCA 6D; `-3,64%` trên 81D) và **`ARI` nhảy vọt hơn 4,7 lần** (`0,0534` $\rightarrow$ `0,2544`), `Purity` tăng mạnh từ `61,6%` lên **`78,56%`** nhờ tách được khối dữ liệu chính thành hai cụm đối lập (`Legitimate` chủ đạo vs. `Phishing` ngụy trang) bên cạnh cụm thứ ba gồm các URL `Phishing` cực đoan.
2. **Hiệu quả rõ rệt của giảm chiều PCA đối với `K-Means`**: Khi nén từ `81D` về `PCA 6D` (tại $k = 3$), độ gắn kết nội tại **`Silhouette` tăng gấp 3,4 lần** (`0,0648` $\rightarrow$ `0,2206`), **`Davies-Bouldin` giảm hơn một nửa** (`3,4468` $\rightarrow$ `1,6655`), tốc độ hội tụ nhanh hơn `2,6` lần (`0,057s` vs `0,151s`), trong khi vẫn bảo toàn và thậm chí nhỉnh hơn về tương ứng nhãn thật (`ARI = 0,2544` vs `0,2534`; `Homogeneity = 0,2803` vs `0,2747`). Ngoài ra trên `81D`, `K-Means` có dao động bất ổn ở $k = 5$ (`ARI` tụt xuống `0,1022` do rơi vào cực tiểu cục bộ nhiều chiều), còn trên `PCA 6D` đường cong tăng trưởng hoàn toàn mượt mà và đạt `Purity = 80,72%`, `Homogeneity = 0,3793` ở $k = 5$.

### 4.2.3. Kết quả `DBSCAN`: Biểu đồ `k-distance`, Lời nguyền số chiều và Phát hiện URL ngoại lai (`-1`)

Để xác định cặp siêu tham số $(\varepsilon, m_{\min})$ trên `PCA 6D`, nhóm vẽ đường cong `k-distance` với $m_{\min} \in \{10, 15, 20\}$ và đối chiếu trực tiếp với đường cong `k-distance` trên không gian gốc `81D` (Hình 4.6).

![Biểu đồ k-distance chọn eps cho DBSCAN](../outputs/figures/fig_2_3_dbscan_kdistance.png)

*Hình 4.6. Biểu đồ `k-distance` trên không gian `PCA 6D` xác định vùng khuỷu tay tại `eps = 2,0, min_samples = 20` (trái) và minh chứng lời nguyền số chiều khi so sánh khoảng cách lân cận trên `Gốc 81D` vs. `PCA 6D` (phải).*

Từ Hình 4.6 và bảng khảo sát siêu tham số `DBSCAN` (Bảng 4.5) rút ra kết luận rất rõ ràng:
- **Minh chứng thực nghiệm cho Lời nguyền số chiều trên `81D`**: Trên không gian gốc `81D`, khoảng cách tới láng giềng thứ 20 tăng vọt gấp ~3,5 lần so với `PCA 6D` (trung vị `4,83` so với `1,08`). Nếu chạy `DBSCAN` với tham số khởi đầu (`eps = 2,5, min_samples = 10`) trên `81D`, tới **83,17% tập dữ liệu (`9.505` URL)** bị phân loại thành nhiễu `-1` (với tỷ lệ phishing trong nhiễu chỉ là `48,89%`, tức gần như ngẫu nhiên) và vỡ vụn thành `62` cụm nhỏ. Ngay cả khi nới `eps = 7,0, min_samples = 20` theo đường cong `k-distance` của `81D`, chất lượng nội tại vẫn thấp (`Silhouette = 0,1860`, `DBI = 1,1096`).
- **Hiệu quả chọn `eps = 2,0, min_samples = 20` trên `PCA 6D`**: Trên Hình 4.6 (trái), đường cong `20-distance` uốn gắt ngay tại phân vị `P87,6` tương ứng **`eps = 2,0`**. Tại cấu hình này, `DBSCAN` đạt **`Silhouette = 0,4123`** (trên cụm lõi; `0,3555` trên toàn bộ mẫu) và **`DBI = 0,5549`** (tốt nhất trong toàn bộ các mô hình phân cụm!), tách được **04 cụm mật độ** và cô lập chính xác **807 điểm nhiễu/ngoại lai (`7,06%`)**, trong đó tới **94,80% (`765/807` URL) là trang `phishing`**.

**Bảng 4.5.** *Tổng hợp so sánh định lượng giữa `K-Means` và `DBSCAN` trên không gian gốc (`81D`) vs. giảm chiều `PCA`.*

| Thuật toán & Cấu hình | Không gian | Số cụm | Điểm nhiễu (`-1`) | Silhouette | Davies-Bouldin | ARI | NMI | Homogeneity | Purity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K-Means (k=2)` | Gốc 81D | 2 | 0 (0,00%) | 0,3284 | 2,8030 | 0,0561 | 0,1558 | 0,1196 | 0,6185 |
| `K-Means (k=3)` | Gốc 81D | 3 | 0 (0,00%) | 0,0648 | 3,4468 | 0,2534 | 0,2357 | 0,2747 | 0,7840 |
| `K-Means (k=3)` | PCA 52D (90%) | 3 | 0 (0,00%) | 0,0743 | 3,2170 | 0,2536 | 0,2365 | 0,2761 | 0,7844 |
| `K-Means (k=3)` | PCA 27D (1/3) | 3 | 0 (0,00%) | 0,1079 | 2,6698 | 0,2479 | 0,2320 | 0,2709 | 0,7813 |
| **`K-Means (k=3 – chính)`** | **PCA 6D** | **3** | **0 (0,00%)** | **0,2206** | **1,6655** | **0,2544** | **0,2388** | **0,2803** | **0,7856** |
| `K-Means (k=5 – phân rã mịn)` | PCA 6D | 5 | 0 (0,00%) | 0,2447 | 1,3329 | **0,2853** | **0,2660** | **0,3793** | **0,8072** |
| `DBSCAN (eps=2,5, ms=10)` | Gốc 81D | 62 | 9.505 (83,17%) | 0,4435 | 0,8400 | 0,0026 | 0,1281 | 0,1634 | 0,5926 |
| `DBSCAN (eps=7,0, ms=20)` | Gốc 81D | 10 | 987 (8,64%) | 0,1860 | 1,1096 | 0,0203 | 0,0656 | 0,0598 | 0,5875 |
| **`DBSCAN (eps=2,0, ms=20)`** | **PCA 6D** | **4** | **807 (7,06%)** | **0,4123** | **0,5549** | 0,0272 | 0,1109 | 0,0881 | 0,5945 |

### 4.2.4. Trực quan hóa kép (Màu sắc – Hình dạng điểm) và Phân tích mối quan hệ cụm với nhãn thực tế

Đáp ứng yêu cầu cốt lõi của Mục 2.3, Hình 4.7 và Hình 4.8 hiển thị kết quả phân cụm trên đồng thời không gian tuyến tính `PCA 2D` và phi tuyến `t-SNE 2D` với **mã hóa kép**: **màu sắc (color)** biểu thị cụm phân hoạch và **hình dạng điểm (marker shape)** biểu thị nhãn thực tế (`○` hình tròn = `Legitimate`, `△` hình tam giác = `Phishing`).

![Trực quan hóa kép K-Means trên PCA 2D và t-SNE 2D](../outputs/figures/fig_2_3_clustering_kmeans_color_shape.png)

*Hình 4.7. Trực quan hóa phân cụm `K-Means (k=3, PCA 6D)` trên không gian `PCA 2D` (trái) và `t-SNE 2D` (phải) phân biệt đồng thời cụm bằng màu sắc và nhãn thực tế bằng hình dạng điểm.*

![Trực quan hóa kép DBSCAN trên PCA 2D và t-SNE 2D](../outputs/figures/fig_2_3_clustering_dbscan_color_shape.png)

*Hình 4.8. Trực quan hóa phân cụm `DBSCAN (eps=2,0, min_samples=20, PCA 6D)` trên `PCA 2D` (trái) và `t-SNE 2D` (phải), nổi bật vùng ngoại lai `Noise (-1)` (đỏ, 94,8% Phishing) và cụm vệ tinh `Cụm 1` (vàng, 100% Phishing).*

**Bảng 4.6.** *Phân bố tỷ lệ nhãn thực tế `legitimate` vs. `phishing` trong từng cụm của `K-Means (k=3)` và `DBSCAN (eps=2,0, ms=20)` trên `PCA 6D` (`n = 11.429`).*

| Mô hình | Cụm | Số mẫu | Tỷ trọng (%) | `Legitimate` (0) | `Phishing` (1) | Lớp chủ đạo | Độ thuần khiết cụm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `K-Means (k=3)` | **Cụm 0** | 5.845 | 51,14% | 4.555 (**77,93%**) | 1.290 (22,07%) | `legitimate` | 77,93% |
| `K-Means (k=3)` | **Cụm 1** | 4.494 | 39,32% | 1.149 (25,57%) | 3.345 (**74,43%**) | `phishing` | 74,43% |
| `K-Means (k=3)` | **Cụm 2** | 1.090 | 9,54% | 11 (1,01%) | 1.079 (**98,99%**) | `phishing` | **98,99%** |
| `DBSCAN` | **Cụm 0 (Lõi chính)** | 10.266 | 89,82% | 5.673 (55,26%) | 4.593 (44,74%) | `legitimate` | 55,26% |
| `DBSCAN` | **Cụm 1 (Vệ tinh)** | 301 | 2,63% | 0 (0,00%) | 301 (**100,00%**) | `phishing` | **100,00%** |
| `DBSCAN` | **Cụm 2 (Vệ tinh)** | 28 | 0,24% | 0 (0,00%) | 28 (**100,00%**) | `phishing` | **100,00%** |
| `DBSCAN` | **Cụm 3 (Vệ tinh)** | 27 | 0,24% | 0 (0,00%) | 27 (**100,00%**) | `phishing` | **100,00%** |
| `DBSCAN` | **Noise / Ngoại lai (`-1`)** | **807** | **7,06%** | 42 (5,20%) | **765 (94,80%)** | `phishing` | **94,80%** |

![Phân bố lớp trong cụm và hồ sơ đặc trưng cụm nhiễu DBSCAN](../outputs/figures/fig_2_3_cluster_composition_and_noise.png)

*Hình 4.9. Tỷ lệ `Legitimate` vs. `Phishing` trong từng cụm (trái) và Top 10 đặc trưng làm nổi bật nhóm URL ngoại lai/nhiễu `Cluster -1` của `DBSCAN` (phải).*

**Nhận xét chuyên sâu về mối quan hệ cụm – nhãn thực tế và hồ sơ nhóm URL ngoại lai (`Cluster -1`)**:
1. **Cấu trúc 3 phân khúc tự nhiên từ `K-Means`**: Hình 4.7 và Bảng 4.6 cho thấy dù không hề biết nhãn `status`, `K-Means` vẫn tự phân tách rõ 3 phân khúc hành vi: (i) **Cụm 0** (`51,14%` dữ liệu, **77,93% `legitimate`**, tập trung góc dưới trái PCA 2D với dày đặc hình tròn xanh) là nhóm trang hợp pháp tiêu chuẩn; (ii) **Cụm 1** (`39,32%` dữ liệu, **74,43% `phishing`**, hình tam giác vàng) là các trang lừa đảo ngụy trang khá giống trang thật; và (iii) **Cụm 2** (`9,54%` dữ liệu, **98,99% `phishing`**, hình tam giác đỏ kéo dài về bên phải `PC1 > 4`) là nhóm URL lừa đảo có cấu trúc dị biệt cực đoan. Khi tăng lên $k = 5$, một cụm giao thoa rõ rệt xuất hiện (`2.240` mẫu, `53,4% phishing / 46,6% legitimate`), giải thích vì sao học không giám sát chỉ đạt ngưỡng `Purity ≈ 78–81%` và khẳng định sự cần thiết của các mô hình phân loại có giám sát ở Mục 2.4.
2. **Tại sao `DBSCAN` có `ARI` thấp nhưng giá trị an ninh mạng cực cao**: Trên `PCA 6D`, phần lớn trang `legitimate` và `phishing` ngụy trang nằm nối liền nhau tạo thành một dải mật độ liên tục (`Cụm 0`: `89,82%` dữ liệu), khiến `DBSCAN` gộp chúng vào một cụm lõi duy nhất (do đó `ARI = 0,0272` thấp). Tuy nhiên, sức mạnh thực sự của `DBSCAN` nằm ở khả năng **phát hiện bất thường không cần nhãn**:
   - **03 cụm vệ tinh (`Cụm 1, 2, 3` – tổng `356` mẫu)** đạt độ thuần khiết tuyệt đối **`100,00% phishing`**, thể hiện rõ thành cụm đảo vàng tách biệt hoàn toàn trên cả `PCA 2D` (vùng `PC1 ≈ 6, PC2 ≈ -1,8`) và `t-SNE 2D` (vùng `tSNE1 ≈ 70`). Đây là dấu vết đặc trưng của các chiến dịch phát tán hàng loạt từ cùng một bộ *phishing kit*.
   - **Nhóm điểm nhiễu / ngoại lai (`Cluster -1` – `807` URL, `7,06%`)** tập trung tới **`94,80%` là `phishing`** (`765/807` mẫu). Phân tích độ lệch trung bình chuẩn hóa $\Delta z$ giữa `Noise (-1)` và `Cụm lõi` (Hình 4.9 phải) cho thấy **toàn bộ Top 15 đặc trưng dị biệt nhất đều thuộc nhóm URL**: `length_url` trung bình `168,42` ký tự so với `52,98` ($\Delta z = +2,09\sigma$), `longest_word_path` (`49,60` vs `7,60`, $+1,82\sigma$), `ratio_digits_url` (`20,4%` vs `4,2%`, $+1,82\sigma$), `ip` dùng trực tiếp địa chỉ IP (`65,6%` vs `11,2%`, $+1,52\sigma$) và `nb_eq` số tham số truy vấn (`1,69` vs `0,19`, $+1,51\sigma$). Các ví dụ điển hình nhất trong `Cluster -1` gồm những URL giả mạo đăng nhập Microsoft/OpenID dài `390 – 1.386` ký tự hoặc trỏ thẳng tới IP như `http://98.126.214.77/ap/signin?openid...` (`430` ký tự, `24` dấu chấm, `PageRank = 0`) và `http://licogi18.com.vn/login.microsoftonline.com/login.php?...` (`1.386` ký tự, `19` dấu `=`).

---

## 4.3. Thực nghiệm Phân loại chính – Nhóm 2: `Logistic Regression` *(Mục 2.4a, 2.4b – Thành viên 2)*

### 4.3.1. Kết quả đa kịch bản (Không gian đặc trưng & 03 tỷ lệ chia mẫu `4:1`, `7:3`, `6:4`)

Thực nghiệm `Logistic Regression` được chạy bằng lệnh `scripts/run_pipeline.py --stage classify --group group2` trên **chính xác cùng 03 tập chia phân tầng và 04 không gian đặc trưng không rò rỉ dữ liệu** như Nhóm 1 (`GaussianNB`, `Decision Tree`). Bảng 4.7 và Bảng 4.8 tổng hợp kết quả toàn diện (trích từ `classification_member2_logreg_all_scenarios.csv`).

**Bảng 4.7.** *Kết quả `Logistic Regression` trên 04 không gian đặc trưng (kịch bản chuẩn `4:1` – 80% Train / 20% Validation).*

| Không gian đặc trưng | Số chiều | Cấu hình mô hình | Train F1 | Val F1 | Gap (Tr−Val) | Val Acc | Val Prec | Val Rec | Val FPR | Val ROC-AUC | Val PR-AUC | Độ thưa (%) | Tốc độ ($\mu s$/URL) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (URL+HTML+Ext)** | 81 | `L2 (C=100 – Weak)` | 0,9515 | 0,9349 | +0,0166 | 0,9353 | 0,9399 | 0,9300 | 0,0595 | **0,9806** | **0,9806** | 0,0% | 0,37 |
| **Full (URL+HTML+Ext)** | 81 | **`L2 (C=1 – Tuned)`** | 0,9509 | **0,9372** | **+0,0137** | **0,9374** | 0,9409 | **0,9335** | 0,0586 | 0,9803 | 0,9801 | 0,0% | 0,52 |
| **Full (URL+HTML+Ext)** | 81 | `L1 (C=1 – Tuned)` | 0,9513 | 0,9367 | +0,0146 | 0,9370 | **0,9416** | 0,9318 | **0,0577** | 0,9804 | 0,9802 | 4,9% | 1,28 |
| **Full (URL+HTML+Ext)** | 81 | **`L1 (C=0,1 – Sparse)`** | 0,9490 | 0,9350 | +0,0140 | 0,9353 | 0,9383 | 0,9318 | 0,0612 | 0,9802 | 0,9794 | **28,4%** | 0,63 |
| **URL-Only (sớm)** | 55 | `L2 (C=1 – Tuned)` | 0,8485 | 0,8439 | **+0,0046** | 0,8482 | 0,8685 | 0,8206 | 0,1242 | 0,9367 | 0,9388 | 0,0% | 0,31 |
| **URL-Only (sớm)** | 55 | `L1 (C=0,1 – Sparse)` | 0,8458 | 0,8410 | +0,0048 | 0,8451 | 0,8643 | 0,8189 | 0,1286 | 0,9352 | 0,9375 | 12,7% | **0,20** |
| **PCA ($\ge 90\%$ var)** | 52 | `L2 (C=1 – Tuned)` | 0,9461 | 0,9302 | +0,0159 | 0,9300 | 0,9278 | 0,9326 | 0,0726 | 0,9783 | 0,9769 | 0,0% | 0,24 |
| **Factor Analysis (1/3)** | 27 | `L2 (C=1 – Tuned)` | 0,9349 | 0,9223 | +0,0125 | 0,9226 | 0,9252 | 0,9195 | 0,0744 | 0,9728 | 0,9707 | 0,0% | 0,23 |

**Bảng 4.8.** *Kiểm chứng độ ổn định của `Logistic Regression (L2, C=1)` và `L1 (C=0,1 – Sparse)` qua 03 tỷ lệ chia `4:1`, `7:3`, `6:4`.*

| Tỷ lệ chia | Không gian | Cấu hình mô hình | Train F1 | Val F1 | Gap (Tr−Val) | Val Acc | Val Recall | Val FPR | Val ROC-AUC |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4:1** (80–20) | Full 81D | `LogReg L2 (C=1)` | 0,9509 | 0,9372 | +0,0137 | 0,9374 | 0,9335 | 0,0586 | 0,9803 |
| **4:1** (80–20) | Full 81D | `LogReg L1 (C=0,1)` | 0,9490 | 0,9350 | +0,0140 | 0,9353 | 0,9318 | 0,0612 | 0,9802 |
| **7:3** (70–30) | Full 81D | `LogReg L2 (C=1)` | 0,9492 | **0,9420** | **+0,0072** | **0,9423** | **0,9382** | **0,0536** | **0,9831** |
| **7:3** (70–30) | Full 81D | `LogReg L1 (C=0,1)` | 0,9484 | 0,9417 | +0,0067 | 0,9420 | 0,9382 | 0,0542 | 0,9830 |
| **6:4** (60–40) | Full 81D | `LogReg L2 (C=1)` | 0,9492 | **0,9429** | **+0,0063** | **0,9431** | **0,9388** | **0,0525** | **0,9834** |
| **6:4** (60–40) | Full 81D | `LogReg L1 (C=0,1)` | 0,9478 | 0,9424 | +0,0054 | 0,9427 | 0,9383 | 0,0529 | **0,9840** |
| **6:4** (60–40) | PCA 90% (52D) | `LogReg L2 (C=1)` | 0,9430 | 0,9397 | +0,0033 | 0,9396 | 0,9405 | 0,0612 | 0,9818 |
| **6:4** (60–40) | URL-Only (55D) | `LogReg L2 (C=1)` | 0,8456 | 0,8521 | -0,0065 | 0,8565 | 0,8263 | 0,1133 | 0,9393 |

**Nhận xét và đối chiếu với Nhóm 1 (`GaussianNB` & `Decision Tree`)**:
- **Vượt trội trên không gian gốc và cực kỳ bền vững với giảm chiều**: Trên `Full 81D (4:1)`, `LogReg L2 (C=1)` đạt `Val F1 = 0,9372`, `Val ROC-AUC = 0,9803`, `FPR = 5,86%` — **cao hơn cả hai mô hình Nhóm 1** là `GaussianNB (Tuned)` (`F1 = 0,6715`, `AUC = 0,9260`) lẫn `DecisionTree (Pruned)` (`F1 = 0,9285`, `AUC = 0,9665`, `FPR = 6,82%`). Đặc biệt trên không gian giảm chiều **`PCA 90%` (`52D`)**, `Logistic Regression` chỉ giảm nhẹ `-0,70%` (`0,9302`, thậm chí đạt `0,9397` ở tỷ lệ `6:4`), vượt xa `DecisionTree (Pruned)` (`0,8935`, chênh tới **`+3,67%`**). Nguyên nhân toán học rất rõ: siêu phẳng tuyến tính $\mathbf{w}^\top \mathbf{x} + b = 0$ **bất biến dưới phép xoay trực giao của PCA**, còn cây quyết định chỉ cắt song song theo từng trục nên bị suy giảm khi trục bị xoay. Ngay cả khi nén chỉ còn `1/3` số chiều (`Factor Analysis 27D`), `Logistic Regression` vẫn đạt `Val F1 = 0,9223 – 0,9314`, `AUC = 0,9728 – 0,9785` và giảm thời gian huấn luyện gấp ~4 lần (`49,9ms` vs `172,7ms`).
- **Độ ổn định cao khi giảm lượng dữ liệu huấn luyện**: Khi chuyển từ `4:1` sang `7:3` và `6:4` (chỉ dùng 60% dữ liệu huấn luyện), hiệu năng kiểm thử không hề suy giảm mà thậm chí tăng ổn định lên `Val F1 = 0,9429`, `AUC = 0,9834`, `Gap = +0,0063`, cho thấy mô hình tuyến tính có độ phức tạp kiểm soát tốt và khả năng khái quát hóa rất cao.

### 4.3.2. Chẩn đoán Overfitting & Regularization (`L2` vs. `L1` và độ thưa đặc trưng)

**Bảng 4.9.** *Khảo sát ảnh hưởng của chuẩn phạt `L2` và `L1` qua dải hệ số $C \in [0,001; 100]$ (`Full 81D`, `split_4_1`).*

| Chuẩn phạt | Hệ số $C$ | Train F1 | Val F1 | Gap (Tr−Val) | Val ROC-AUC | Val FPR | Val FNR | Số biến $w_j \neq 0$ | Độ thưa (%) | Chuẩn $\|\mathbf{w}\|_2$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L2** | 0,001 | 0,9360 | 0,9248 | +0,0113 | 0,9745 | 0,0691 | 0,0805 | 81 / 81 | 0,0% | 1,2003 |
| **L2** | 0,01 | 0,9468 | 0,9294 | +0,0174 | 0,9793 | 0,0682 | 0,0726 | 81 / 81 | 0,0% | 2,4534 |
| **L2** | 0,1 | 0,9494 | 0,9348 | +0,0146 | 0,9800 | 0,0647 | 0,0656 | 81 / 81 | 0,0% | 3,9353 |
| **L2** | **1,0** | 0,9509 | **0,9372** | **+0,0137** | 0,9803 | **0,0586** | 0,0665 | 81 / 81 | 0,0% | 5,5279 |
| **L2** | 10,0 | 0,9514 | 0,9349 | +0,0166 | 0,9806 | 0,0586 | 0,0709 | 81 / 81 | 0,0% | 7,0616 |
| **L2** | 100,0 | 0,9515 | 0,9349 | +0,0166 | 0,9806 | 0,0595 | 0,0700 | 81 / 81 | 0,0% | 7,3091 |
| **L1** | 0,001 | 0,8730 | 0,8541 | +0,0188 | 0,9383 | 0,1960 | 0,1085 | 3 / 81 | **96,3%** | 1,0668 |
| **L1** | 0,01 | 0,9349 | 0,9184 | +0,0164 | 0,9756 | 0,0849 | 0,0787 | 29 / 81 | **64,2%** | 2,1442 |
| **L1** | **0,1** | 0,9490 | 0,9350 | **+0,0140** | 0,9802 | 0,0612 | 0,0682 | **58 / 81** | **28,4%** | 3,8802 |
| **L1** | **1,0** | 0,9513 | **0,9367** | +0,0146 | 0,9804 | **0,0577** | 0,0682 | 77 / 81 | 4,9% | 6,0689 |
| **L1** | 10,0 | 0,9517 | 0,9339 | +0,0177 | 0,9806 | 0,0586 | 0,0726 | 79 / 81 | 2,5% | 7,4282 |
| **L1** | 100,0 | 0,9518 | 0,9339 | +0,0178 | **0,9807** | 0,0586 | 0,0726 | 80 / 81 | 1,2% | 7,5841 |

![Phân tích Regularization L2 vs L1 và độ thưa đặc trưng](../outputs/figures/fig_2_4_group2_logreg_regularization.png)

*Hình 4.10. Chẩn đoán Underfit/Overfit qua đường cong Train vs. Validation F1 theo $C$ (trái) và khả năng chọn lọc đặc trưng thưa của chuẩn phạt `L1` so với `L2` kèm đường `Val ROC-AUC` (phải).*

Từ Bảng 4.9 và Hình 4.10 rút ra hai nhận định trọng tâm:
1. **Biên giới Underfit – Tối ưu – Overfit nhẹ theo $C$**: Ở vùng phạt rất mạnh ($C = 0,001$), trọng số bị ép quá nhỏ ($\|\mathbf{w}\|_2 \approx 1,07 – 1,20$) gây **Underfitting** rõ rệt (đặc biệt `L1` chỉ còn đúng 3 biến khác 0, `Val F1` tụt xuống `0,8541`). Khi tăng lên **$C = 1,0$**, cả `L2` (`Val F1 = 0,9372`, `Gap = +0,0137`) và `L1` (`Val F1 = 0,9367`) đều đạt đỉnh tối ưu. Nếu tiếp tục nới phạt lên $C = 10$ và $100$, chuẩn trọng số $\|\mathbf{w}\|_2$ phình to (`7,31 – 7,58`), `Train F1` nhích lên (`0,9515 – 0,9518`) nhưng `Val F1` giảm nhẹ (`0,9349 / 0,9339`) và khoảng cách Overfit giãn rộng (`+0,0166 – +0,0178`), chứng minh tác dụng thiết thực của Regularization.
2. **Hiệu quả chọn lọc đặc trưng thưa (Sparsity) của `L1`**: Trong khi `L2` luôn giữ toàn bộ `81/81` biến khác 0, chuẩn phạt **`L1` ở $C = 0,1$** triệt tiêu hoàn toàn **`23/81` đặc trưng dư thừa (`28,4%` độ thưa)** — chỉ giữ lại `58` đặc trưng — nhưng vẫn bảo toàn `Val F1 = 0,9350` và `Val ROC-AUC = 0,9802` (chỉ thấp hơn mô hình đầy đủ 81 biến `0,0022 F1` và `0,0001 AUC`). Thậm chí ở $C = 0,01$, `L1` cắt bỏ tới `64,2%` đặc trưng (chỉ giữ `29` biến) mà vẫn giữ được `AUC = 0,9756`, rất hữu ích để cắt giảm chi phí trích xuất đặc trưng trong thực tế.

### 4.3.3. Phân tích theo nhóm biến (`URL-Only` vs. `Full`) và độ nhạy theo khoảng độ dài URL (`length_url`)

**Bảng 4.10.** *Độ ổn định của `Logistic Regression (L2, C=1)` theo 05 khoảng độ dài `length_url` giữa `Full (81D)` và `URL-Only (55D)` trên tập Validation `4:1` (`n = 2.286`).*

| Khoảng độ dài `length_url` | Số mẫu | Tỷ lệ Phishing | `Full 81D` – F1 | `Full 81D` – Recall | `Full 81D` – FPR | `URL-Only 55D` – F1 | `URL-Only 55D` – Recall | `URL-Only 55D` – FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`<= 35` ký tự** (Rất ngắn) | 653 | 33,23% | **0,8966** | 0,8387 | **0,0161** | 0,6759 | 0,5622 | 0,0505 |
| **`36 – 50` ký tự** (Ngắn) | 549 | 49,00% | **0,9307** | 0,9480 | 0,0857 | 0,7813 | 0,7770 | 0,2036 |
| **`51 – 75` ký tự** (Trung bình) | 538 | 47,96% | **0,9245** | 0,9496 | 0,0964 | 0,8390 | 0,8682 | 0,1857 |
| **`76 – 120` ký tự** (Dài) | 348 | 61,49% | **0,9649** | 0,9626 | 0,0522 | **0,9555** | **0,9533** | **0,0672** |
| **`> 120` ký tự** (Rất dài) | 198 | 93,43% | **0,9781** | 0,9676 | 0,1538 | **0,9781** | **0,9676** | 0,1538 |

Bảng 4.10 (trực quan hóa tại Hình 4.14 bên trái) chỉ ra một quy luật mang tính quyết định đối với thiết kế hệ thống phòng thủ:
- **Ở phân khúc URL dài (`76–120` và `>120` ký tự — chiếm `23,9%` lưu lượng và chứa `61,5% – 93,4%` là phishing)**: Chỉ dùng nhóm đặc trưng `URL-Only (55D)` đã đạt **`F1 = 0,9555 – 0,9781`** và **`Recall = 95,3% – 96,8%`**, **gần như ngang bằng tuyệt đối** với mô hình `Full (81D)`. Điều này cho thấy kẻ tấn công khi nhồi nhét đường dẫn dài để giả mạo thương hiệu hoặc chèn tham số chuyển hướng đã để lộ đầy đủ bằng chứng ngay trong chuỗi URL.
- **Ở phân khúc URL ngắn (`<= 35` và `36–50` ký tự)**: Hiệu năng `URL-Only` suy giảm mạnh (`F1 = 0,6759` và `0,7813`; `Recall` chỉ đạt `56,2%` với URL `<= 35` ký tự) vì chuỗi URL quá ngắn không đủ ký tự bất thường (ví dụ link rút gọn hoặc tên miền giả mạo ngắn gọn). Trong khi đó, `Full (81D)` vẫn giữ vững **`F1 = 0,8966 – 0,9307`** (`FPR = 1,61%` ở URL `<= 35` ký tự) nhờ bổ sung nhóm đặc trưng nội dung HTML và uy tín External (`google_index`, `page_rank`).

### 4.3.4. Tương quan Dự đoán – Thực tế, Minh bạch trọng số $w_j$ và Phân tích lỗi FP / FN (Mục 2.4b)

![Ma trận nhầm lẫn Logistic Regression](../outputs/figures/fig_2_4_group2_logreg_confusion_matrices.png)

*Hình 4.11. Ma trận nhầm lẫn trên tập Validation `4:1` (`2.286` mẫu) của 04 cấu hình `Logistic Regression` tiêu biểu.*

![Đường cong ROC, Precision-Recall và Phân phối xác suất dự đoán](../outputs/figures/fig_2_4_group2_logreg_roc_pr_prob.png)

*Hình 4.12. Đường cong ROC-AUC (trái), đường cong Precision–Recall (giữa) và biểu đồ phân phối xác suất dự đoán $P(y = \text{phishing} \mid \mathbf{x})$ của `LogReg L2 Full 81D` trên tập Validation `4:1` (phải).*

![Top 12 trọng số dương và âm lớn nhất của Logistic Regression](../outputs/figures/fig_2_4_group2_logreg_coefficients.png)

*Hình 4.13. Top 12 hệ số trọng số chuẩn hóa $w_j$ dương nhất (đẩy mạnh khả năng `Phishing`) và Top 12 âm nhất (đặc trưng của `Legitimate`); dấu `★` đánh dấu các biến được `L1 (C=0,1)` giữ lại.*

![Độ nhạy theo độ dài URL và hồ sơ đặc trưng lỗi FP/FN](../outputs/figures/fig_2_4_group2_logreg_length_sensitivity.png)

*Hình 4.14. So sánh `F1` và `Recall` theo 5 khoảng `length_url` giữa `Full 81D` và `URL-Only` (trái) cùng hồ sơ đặc trưng trung bình của 4 nhóm `TN / FP / FN / TP` (phải).*

1. **Đánh giá tương quan Dự đoán – Thực tế (Hình 4.11 & 4.12)**:
   - Trên tập Validation `4:1` (`2.286` mẫu), `LogReg L2 (C=1, Full 81D)` bắt đúng **`1.067 / 1.143` trang lừa đảo (`Recall = 93,35%`)**, nhận diện đúng **`1.076 / 1.143` trang hợp pháp (`Specificity = 94,14%`, `FPR = 5,86%`)**, đạt **`ROC-AUC = 0,9803`** và **`PR-AUC (AP) = 0,9801`**.
   - Biểu đồ phân phối xác suất $P(y = 1 \mid \mathbf{x})$ (Hình 4.12 phải) tạo **phân bố hai đỉnh (bimodal) cực kỳ sắc nét** dồn về sát `0,0` (`TN` có xác suất trung vị `0,0077`) và sát `1,0` (`TP` có trung vị `0,9963`), trong khi vùng lưỡng lự $(0,2; 0,8)$ rất thưa. Điều này chứng tỏ xác suất đầu ra của `Logistic Regression` được hiệu chỉnh (calibrated) tốt, cho phép linh hoạt dịch chuyển ngưỡng quyết định $\tau$ (ví dụ hạ $\tau$ để tăng `Recall` cho ngân hàng hoặc nâng $\tau$ để giảm `FPR` trên trình duyệt).
2. **Giải thích tính minh bạch qua hệ số trọng số $w_j$ (Hình 4.13)**:
   - **Nhóm trọng số dương lớn nhất (tăng mạnh xác suất `phishing`)**: `longest_words_raw` ($w = +2,93$, $\text{OR} = 18,80$ — từ khóa/chuỗi mã hóa bất thường dài trong URL), `google_index` ($w = +1,56$, $\text{OR} = 4,77$ — trang chưa được Google lập chỉ mục), `phish_hints` ($w = +1,56$, $\text{OR} = 4,75$ — từ khóa nhạy cảm như `login`, `signin`, `verify`, `bank`), `length_hostname` ($w = +1,08$), `nb_semicolumn` ($w = +1,05$) và `ratio_extHyperlinks` ($w = +0,51$).
   - **Nhóm trọng số âm lớn nhất (đặc trưng của trang `legitimate`)**: `page_rank` ($w = -1,69$, $\text{OR} = 0,18$ — uy tín tên miền cao giảm mạnh nguy cơ phishing), `nb_hyphens` ($w = -1,19$ — thường xuất hiện trong slug bài viết/tin tức hợp pháp sau khi đã kiểm soát `length_url`), `nb_hyperlinks` ($w = -1,14$ — trang thật có hệ sinh thái liên kết phong phú), `nb_www` ($w = -1,11$) và `domain_age` ($w = -0,51$).
   - Đáng chú ý, hầu hết các đặc trưng cốt lõi ở cả hai đầu cực đều mang dấu `★` (được `L1 C=0,1` giữ lại), trong khi các biến cộng tuyến dư thừa như `avg_word_path` hay `nb_and` bị `L1` loại sạch về `0`.
3. **Phân tích nguyên nhân các ca lỗi False Positive (`67` ca) và False Negative (`76` ca)** (Hình 4.14 phải & `classification_member2_logreg_error_cases.csv`):
   - **False Positive (`67` ca = `2,93%` – chặn nhầm web sạch)**: Nhóm này có `mean google_index = 0,79` (đa số là trang hợp pháp nhỏ/blog cá nhân/trang nội bộ chưa được Google lập chỉ mục, `mean nb_hyperlinks = 47,6` thấp hơn 3 lần so với `TN = 144,5`). Ca điển hình nhất là `https://accounts.google.com/ServiceLogin?service=blogger&hl=pt...` bị chặn nhầm với $P = 1,000$ dù có `page_rank = 10` và `domain_age = 8.348` ngày: do URL đăng nhập chính chủ quá dài (`189` ký tự) và chứa nhiều từ khóa nhạy cảm (`brand_in_path` đóng góp `+3,92`, `nb_colon +3,12`, `phish_hints +3,09`), tổng tuyến tính dương đã áp đảo hoàn toàn điểm uy tín `page_rank = 10`. Đây là **minh chứng kinh điển cho giới hạn của mô hình tuyến tính cộng tính**: nó không tự học được quy luật tương tác phi tuyến dạng *"nếu `page_rank = 10` VÀ thuộc tên miền gốc uy tín thì bỏ qua dấu hiệu `phish_hints`"*.
   - **False Negative (`76` ca = `3,32%` – bỏ lọt web lừa đảo)**: Nhóm này có hồ sơ rất giống trang sạch (`mean page_rank = 3,67`, `mean google_index = 0,38`, `mean nb_hyperlinks = 89,6` so với `TP = 28,6`). Phân tích từng ca cụ thể lộ rõ 03 thủ đoạn qua mặt bộ phân loại tuyến tính: (i) **Trang web lâu năm bị chiếm quyền (compromised legitimate sites)** như `http://www.hogsandheifers.com/wp-content/gallery/...` (`domain_age = 8.034` ngày, `401` hyperlinks, `PageRank = 4`); (ii) **URL rút gọn siêu ngắn** như `http://tny.im/a6p~` (`18` ký tự, đã được Google index, `P = 0,028`); và (iii) **URL chứa giá trị ngoại lai lớn ở biến mang trọng số âm** (như URL có hàng loạt dấu gạch nối bị kéo mạnh $w \cdot x = -15,98$ về lớp `legitimate` do tính đơn điệu tuyến tính không bị chặn ngưỡng).

### 4.3.5. Đánh giá tính ứng dụng thực tế: Vai trò tầng lọc nhanh trên trình duyệt

Tổng hợp cả kết quả phân cụm không giám sát (Mục 4.2) và phân loại `Logistic Regression` (Mục 4.3), có thể khẳng định **`Logistic Regression` là lựa chọn tối ưu nhất cho tầng lọc nhanh trên trình duyệt (Browser Extension / Client-side Edge Filter)** vì 04 lý do kỹ thuật rõ rệt:
1. **Độ trễ suy luận dưới 1 micro-giây (`0,20 – 0,52 µs/URL`)**: Phép suy luận chỉ gồm đúng một tích vô hướng $\sigma(\mathbf{w}^\top \mathbf{x} + b)$, xử lý trên **1,9 – 5,0 triệu URL/giây** trên CPU thông thường, hoàn toàn không gây giật lag khi người dùng duyệt web.
2. **Dấu chân bộ nhớ siêu nhỏ & minh bạch**: Chỉ cần lưu `58` số thực (với `L1 C=0,1` đạt `F1 = 0,935`, `AUC = 0,980`) hoặc `55` số thực (`URL-Only`), tốn chưa tới **1 KB bộ nhớ**, dễ dàng triển khai trực tiếp bằng JavaScript/WebAssembly và có thể giải thích tức thì cho người dùng lý do cảnh báo qua từng đóng góp $w_j x_j$.
3. **Khả năng phân tầng rủi ro nhờ xác suất hiệu chỉnh tốt**: Thay vì quyết định cứng `0/1`, xác suất $P(y = 1 \mid \mathbf{x})$ của `Logistic Regression` (cùng cảnh báo bất thường `Cluster -1` của `DBSCAN` với độ chính xác `94,8%`) cho phép thiết kế **kiến trúc phòng thủ hai tầng**:
   - **Tầng 1 (Trình duyệt – 0 độ trễ mạng)**: Chạy `LogReg URL-Only` + bộ lọc ngoại lai `DBSCAN`. Tự động **chặn hoặc cảnh báo ngay lập tức** các URL có độ dài `> 75` ký tự hoặc xác suất $P \ge 0,85$ (vùng mà `URL-Only` đạt `F1 = 95,6% – 97,8%`), và cho đi qua ngay các URL có $P \le 0,15$ thuộc whitelist tên miền phổ biến.
   - **Tầng 2 (Tường lửa doanh nghiệp / Máy chủ kiểm tra sâu)**: Chỉ các URL nằm trong vùng lưỡng lự ($0,15 < P < 0,85$, đặc biệt là URL ngắn `<= 50` ký tự) mới phải thực hiện trích xuất HTML/DOM + truy vấn WHOIS/PageRank và chấm điểm bằng mô hình phi tuyến độ chính xác cao (`SVM RBF` ở phần Thành viên 3) nhằm khắc phục hạn chế tương tác phi tuyến ở các ca `FP`/`FN` như `accounts.google.com` hay trang WordPress bị chiếm quyền.
