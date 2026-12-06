# BẢN NHÁP BÁO CÁO TIỂU LUẬN – PHẦN THÀNH VIÊN 3

> **Phạm vi phụ trách (theo `docs/REPORT_OUTLINE.md`)**:
> - **Chương 2 (Tiểu mục 2.3 – Nhóm 3 & Tiểu mục 2.4)**: Cơ sở lý thuyết ngắn gọn của `SVM (Linear & Kernel RBF)`, lý thuyết `Overfitting / Regularization` và hai mô hình hồi quy cầu nối (`Ridge Regression`, `K-NN Regressor`).
> - **Chương 4 (Tiểu mục 4.3 – phần `SVM RBF` & Tổng hợp đối sánh 04 mô hình; toàn bộ Tiểu mục 4.4)**: Kết quả thực nghiệm Nhóm 3 (`SVM RBF` đối chứng `SVM Linear`), bảng so sánh thống nhất cả 04 mô hình chủ lực (Mục 2.4a, 2.4b) và thực nghiệm chuyển đổi sang bài toán Hồi quy trên giá trị hàm quyết định `decision_function(X)` với dữ liệu gốc vs. nén còn `1/3` số chiều (Mục 2.4c).
> - **Chương 5 (Toàn bộ)**: Tổng kết đóng góp toàn dự án, phân tích hạn chế thực tế và đề xuất kiến trúc triển khai lai 2 tầng (Trình duyệt / Edge + Tường lửa doanh nghiệp).
> - *Lưu ý định dạng khi ghép vào bản Word cuối cùng*: Khổ A4, font **Times New Roman cỡ 13**, căn đều hai bên (Justified), giãn dòng **1.3 – 1.5**. Toàn bộ hình ảnh nhúng từ `../outputs/figures/` đều đạt chuẩn độ phân giải `300 dpi`; toàn bộ số liệu trích xuất chính xác từ các bảng trong `../outputs/tables/`.

---

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT CÁC PHƯƠNG PHÁP SỬ DỤNG *(PHẦN THÀNH VIÊN 3)*

## 2.3. Phân loại có giám sát Nhóm 3: Máy học véc-tơ hỗ trợ (`SVM` – Linear & Kernel RBF)

Máy học véc-tơ hỗ trợ (**Support Vector Machine – SVM**) thuộc họ **mô hình phân biệt cực đại lề (Large-Margin Discriminative Model)**. Với tập huấn luyện $\{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$, trong đó $\mathbf{x}_i \in \mathbb{R}^d$ đã chuẩn hóa và nhãn mã hóa $y_i \in \{-1, +1\}$ (tương ứng `legitimate` và `phishing`), SVM tìm siêu phẳng phân tách $\mathbf{w}^\top \phi(\mathbf{x}) + b = 0$ sao cho **khoảng lề hình học (margin)** $2 / \|\mathbf{w}\|_2$ giữa hai lớp là lớn nhất, đồng thời cho phép một số điểm vi phạm lề thông qua các biến bù mềm $\xi_i \ge 0$ (**Soft-Margin SVM**).

**Bài toán tối ưu gốc (Primal Form)**:
$$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \; \frac{1}{2} \|\mathbf{w}\|_2^2 + C \sum_{i=1}^{n} \xi_i \qquad \text{thỏa mãn} \quad y_i\big(\mathbf{w}^\top \phi(\mathbf{x}_i) + b\big) \ge 1 - \xi_i, \;\; \xi_i \ge 0 \;\; (\forall i = 1,\dots,n)$$

Tương đương ở dạng hàm mất mát không ràng buộc, SVM cực tiểu hóa tổng hàm mất mát bản lề (**Hinge Loss**) kết hợp thành phần hiệu chỉnh L2:
$$\mathcal{J}_{\text{SVM}}(\mathbf{w}, b) = \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^{n} \max\Big(0,\; 1 - y_i\big(\mathbf{w}^\top \phi(\mathbf{x}_i) + b\big)\Big)$$

**Bài toán đối ngẫu (Dual Form) và Thủ thuật Hạt nhân (Kernel Trick)**:
Sử dụng nhân tử Lagrange $\alpha_i \ge 0$, bài toán tối ưu chỉ phụ thuộc vào tích vô hướng giữa các vector đặc trưng trong không gian ánh xạ $\phi(\mathbf{x}_i)^\top \phi(\mathbf{x}_j) = K(\mathbf{x}_i, \mathbf{x}_j)$:
$$\max_{\boldsymbol{\alpha}} \; \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i=1}^{n}\sum_{j=1}^{n} \alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j) \qquad \text{với} \quad 0 \le \alpha_i \le C, \;\; \sum_{i=1}^{n} \alpha_i y_i = 0$$

Chỉ một tập con các mẫu nằm trên hoặc vi phạm biên lề có $\alpha_i > 0$ — được gọi là các **véc-tơ hỗ trợ (Support Vectors – $SV$)**. Hàm quyết định (signed margin score) tại một mẫu mới $\mathbf{x}$ có dạng:
$$f(\mathbf{x}) = \sum_{i \in SV} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b, \qquad \hat{y}(\mathbf{x}) = \operatorname{sign}\big(f(\mathbf{x})\big)$$

Hai lựa chọn hạt nhân chính được đối chứng trong dự án:
1. **Hạt nhân tuyến tính (`SVM Linear`)**: $K(\mathbf{x}_i, \mathbf{x}) = \mathbf{x}_i^\top \mathbf{x}$. Trọng số gộp gọn thành một véc-tơ duy nhất $\mathbf{w} = \sum_{i \in SV} \alpha_i y_i \mathbf{x}_i \in \mathbb{R}^d$, nên chi phí suy luận chỉ là $O(d)$ (cực nhanh, tương đương `Logistic Regression`), nhưng chỉ phân tách được bằng siêu phẳng tuyến tính.
2. **Hạt nhân Gaussian RBF (`SVM Kernel RBF`)**:
   $$K_{\text{RBF}}(\mathbf{x}_i, \mathbf{x}) = \exp\big(-\gamma \|\mathbf{x}_i - \mathbf{x}\|_2^2\big), \qquad \gamma > 0$$
   Ánh xạ dữ liệu vào không gian Hilbert vô hạn chiều, cho phép học các ranh giới phi tuyến trơn và tổ hợp điều kiện phức tạp giữa các nhóm đặc trưng URL, HTML và External. Tuy nhiên, vì không thể gộp $\mathbf{w}$ về không gian gốc, mỗi lượt suy luận đòi hỏi tính tổng hàm mũ trên toàn bộ $n_{SV}$ véc-tơ hỗ trợ với độ phức tạp **$O(n_{SV} \cdot d)$**.

**Vai trò hai siêu tham số hiệu chỉnh $(C, \gamma)$**:
- **Hệ số phạt $C > 0$**: Điều khiển đánh đổi giữa độ rộng lề và lỗi huấn luyện. $C$ nhỏ ưu tiên lề rộng, chấp nhận nhiều vi phạm biên (dễ **Underfitting** nếu quá nhỏ); $C$ rất lớn phạt nặng mọi sai sót trên tập huấn luyện, ép ranh giới uốn sát từng điểm (dễ **Overfitting**).
- **Độ rộng hạt nhân $\gamma > 0$**: Quyết định bán kính ảnh hưởng cục bộ của mỗi Support Vector ($\gamma = \text{scale} = \frac{1}{d \cdot \operatorname{Var}(\mathbf{X})}$ là mốc chuẩn hóa theo số chiều). Khi $\gamma$ quá lớn, mỗi mẫu huấn luyện chỉ ảnh hưởng trong một vùng rất hẹp quanh chính nó, khiến mô hình ghi nhớ từng điểm riêng lẻ, kéo theo số lượng Support Vectors $n_{SV}$ tăng vọt và **Overfitting** nghiêm trọng.

---

## 2.4. Lý thuyết Overfitting, Regularization và Hồi quy trên Hàm quyết định

### 2.4.1. Đánh đổi Thiên lệch – Phương sai (Bias–Variance Trade-off) và Hiệu chỉnh

Trong học có giám sát, sai số tổng quát hóa kỳ vọng có thể phân tích thành ba thành phần: $\text{Error} = \text{Bias}^2 + \text{Variance} + \sigma_{\text{noise}}^2$:
- **Underfitting (High Bias)**: Mô hình quá đơn giản hoặc bị hiệu chỉnh quá mạnh (ví dụ `GaussianNB` giả định độc lập mạnh, `Decision Tree` quá nông, `Logistic`/`SVM` đặt $C$ quá nhỏ) dẫn tới hiệu năng thấp trên cả tập `Train` và `Validation`.
- **Overfitting (High Variance)**: Mô hình có độ phức tạp quá cao so với lượng thông tin (ví dụ `Decision Tree` không cắt tỉa, `SVM RBF` có $C$ và $\gamma$ quá lớn) khiến mô hình khớp gần tuyệt đối tập `Train` (`Train F1 ≈ 1,00`) nhưng suy giảm rõ rệt trên tập `Validation`, làm giãn rộng khoảng cách $\Delta_{\text{overfit}} = \text{Metric}_{\text{Train}} - \text{Metric}_{\text{Val}}$.
- **Regularization (Hiệu chỉnh)** bổ sung ràng buộc kiểm soát độ phức tạp cấu trúc hoặc chuẩn trọng số ($\|\mathbf{w}\|_2^2$, $\|\mathbf{w}\|_1$, cắt tỉa `ccp_alpha`, điều tiết $C$ và $\gamma$) nhằm thu hẹp $\Delta_{\text{overfit}}$ và tối ưu hóa khả năng tổng quát hóa.

### 2.4.2. Cầu nối Hồi quy trên điểm hàm quyết định (`Ridge Regression` & `K-NN Regressor`)

Theo yêu cầu Mục 2.4(c), bài toán phân loại nhị phân được chuyển sang bài toán hồi quy bằng cách lấy giá trị liên tục của hàm quyết định $y_{\text{score}, i} = f_{\text{SVM}}(\mathbf{x}_i) \in \mathbb{R}$ từ bộ phân loại `SVM RBF` (chỉ huấn luyện trên tập `train` để chống rò rỉ dữ liệu) làm biến mục tiêu mới. Hai mô hình hồi quy đại diện cho hai trường phái **tuyến tính tham số** và **phi tuyến phi tham số** được đối sánh:

1. **Hồi quy Ridge (`Ridge Regression` – Tuyến tính có hiệu chỉnh L2)**:
   Mô hình xấp xỉ $y_{\text{score}}$ bằng siêu phẳng $\hat{y}(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ thông qua cực tiểu hóa tổng bình phương phần dư cộng phạt L2 với cường độ $\alpha > 0$:
   $$\min_{\mathbf{w}, b} \; \sum_{i=1}^{n} \big(y_{\text{score}, i} - \mathbf{w}^\top \mathbf{x}_i - b\big)^2 + \alpha \|\mathbf{w}\|_2^2$$
   Nghiệm đóng (sau khi quy tâm dữ liệu) là $\hat{\mathbf{w}}_{\text{Ridge}} = (\mathbf{X}^\top \mathbf{X} + \alpha \mathbf{I}_d)^{-1} \mathbf{X}^\top \mathbf{y}_{\text{score}}$. Phạt L2 giúp ổn định nghịch đảo ma trận khi tồn tại đa cộng tuyến giữa các đặc trưng URL/HTML, song bản chất vẫn giới hạn trong lớp hàm tuyến tính toàn cục.

2. **Hồi quy $k$ láng giềng gần nhất (`K-NN Regressor` – Phi tuyến cục bộ)**:
   Là phương pháp học lười (instance-based, phi tham số) không giả định dạng hàm toàn cục. Tại điểm truy vấn $\mathbf{x}$, mô hình tìm tập $\mathcal{N}_k(\mathbf{x})$ gồm $k$ điểm huấn luyện gần nhất theo khoảng cách Euclid $d(\mathbf{x}, \mathbf{x}_j) = \|\mathbf{x} - \mathbf{x}_j\|_2$ và nội suy giá trị đầu ra:
   $$\hat{y}(\mathbf{x}) = \frac{\sum_{j \in \mathcal{N}_k(\mathbf{x})} w_j \, y_{\text{score}, j}}{\sum_{j \in \mathcal{N}_k(\mathbf{x})} w_j}, \qquad \text{với } w_j = \begin{cases} 1 & (\text{uniform}) \\ \frac{1}{\|\mathbf{x} - \mathbf{x}_j\|_2 + \epsilon} & (\text{distance}) \end{cases}$$
   Vì hàm quyết định `SVM RBF` cũng là một tổ hợp trơn phụ thuộc trực tiếp vào khoảng cách Euclid cục bộ $\|\mathbf{x} - \mathbf{x}_i\|_2$, `K-NN Regressor` có thiên kiến quy nạp tương thích cao với bề mặt phi tuyến của SVM, nhưng lại chịu ảnh hưởng của *lời nguyền số chiều* khi số chiều $d$ quá lớn.

**Bộ độ đo định lượng cho bài toán Hồi quy**:
Với $m$ mẫu kiểm thử có giá trị thực $y_i$ và dự đoán $\hat{y}_i$ (trung bình $\bar{y}$):
$$\text{MAE} = \frac{1}{m}\sum_{i=1}^{m}|y_i - \hat{y}_i|, \qquad \text{MSE} = \frac{1}{m}\sum_{i=1}^{m}(y_i - \hat{y}_i)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}, \qquad R^2 = 1 - \frac{\sum_{i=1}^{m}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{m}(y_i - \bar{y})^2}$$

---

# CHƯƠNG 4. THỰC NGHIỆM, ĐÁNH GIÁ VÀ SO SÁNH MÔ HÌNH *(PHẦN THÀNH VIÊN 3)*

## 4.3. Thực nghiệm Phân loại chính *(Tiếp theo – Nhóm 3 & Tổng hợp đối sánh 04 mô hình)*

### 4.3.6. Phân loại Nhóm 3: `SVM Kernel RBF` và đối chứng `SVM Linear`

Toàn bộ thực nghiệm Nhóm 3 được tái lập qua `scripts/run_pipeline.py --stage classify --group group3` trên đúng 03 phép chia phân tầng dùng chung (`4:1`, `7:3`, `6:4`, `random_state=42`) và 04 không gian đặc trưng không rò rỉ dữ liệu (`Full 81D`, `PCA 90% – 52D`, `Factor Analysis 1/3 – 27D`, `URL-Only 55D`) từ `src/data/preprocess.py`. Mô hình `SVM Kernel RBF` sử dụng `SVC(kernel="rbf", probability=False)` và tính trực tiếp `ROC-AUC`, `PR-AUC` từ giá trị hàm quyết định `decision_function(X)`; nhánh đối chứng tuyến tính dùng `LinearSVC` (LIBLINEAR) để đảm bảo hội tụ chính xác trên dữ liệu có ngoại lai nặng và minh họa rõ khác biệt độ phức tạp suy luận $O(d)$ vs. $O(n_{SV} \cdot d)$.

#### (a) Khảo sát Regularization & Chẩn đoán 03 vùng Underfit – Tối ưu – Overfit theo $(C, \gamma)$

Trên kịch bản chuẩn `4:1` (`Full 81D`, 9.143 mẫu train – 2.286 mẫu validation), nhóm khảo sát toàn bộ lưới $C \in \{0,1;\; 1,0;\; 10,0;\; 100,0\} \times \gamma \in \{0,01;\; \text{scale} \approx 0,0123;\; 0,1\}$ (Bảng 4.11 và Hình 4.15).

**Bảng 4.11.** *Khảo sát lưới siêu tham số $(C, \gamma)$ của `SVM Kernel RBF` trên `Full 81D` (Tập `4:1`, nguồn: `classification_member3_svm_c_gamma_sweep.csv`).*

| $\gamma$ (`gamma`) | $C$ | Train Acc | Val Acc | Train F1 | Val F1 | Gap (`Tr−Val`) | Val ROC-AUC | Số SV (`% Train`) | Fit (ms) | Suy luận (µs/URL) | Chẩn đoán vùng |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0,01` | 0,1 | 0,9454 | 0,9318 | 0,9458 | 0,9322 | +0,0136 | 0,9812 | 2.850 (31,2%) | 1.156,0 | 211,55 | Underfit (Chưa khớp) |
| `0,01` | 1,0 | 0,9684 | 0,9497 | 0,9683 | 0,9495 | +0,0187 | 0,9870 | 1.753 (19,2%) | 735,9 | 119,80 | Balanced (Ổn định) |
| `0,01` | 10,0 | 0,9879 | 0,9619 | 0,9878 | 0,9618 | +0,0260 | **0,9895** | 1.452 (15,9%) | 754,3 | 102,28 | Mild Overfit |
| `0,01` | 100,0 | 0,9986 | 0,9563 | 0,9986 | 0,9563 | +0,0423 | 0,9868 | 1.365 (14,9%) | 942,3 | 102,11 | Overfit (Quá khớp) |
| **`scale`** | 0,1 | 0,9456 | 0,9339 | 0,9461 | 0,9345 | +0,0116 | 0,9814 | 2.869 (31,4%) | 1.198,7 | 194,96 | Underfit (Chưa khớp) |
| **`scale`** | 1,0 | 0,9711 | 0,9528 | 0,9710 | 0,9525 | +0,0185 | 0,9873 | 1.825 (20,0%) | 831,6 | 116,77 | Balanced (Ổn định) |
| **`scale`** | **10,0** | **0,9909** | **0,9633** | **0,9909** | **0,9632** | **+0,0277** | **0,9895** | **1.549 (16,9%)** | **693,2** | **105,99** | **Optimal (Tối ưu)** |
| **`scale`** | 100,0 | 0,9995 | 0,9567 | 0,9995 | 0,9568 | +0,0427 | 0,9856 | 1.475 (16,1%) | 844,5 | 93,60 | Overfit (Quá khớp) |
| `0,1` | 0,1 | 0,8379 | 0,8158 | 0,8587 | 0,8412 | +0,0175 | 0,9702 | 6.807 (74,5%) | 2.545,0 | 464,21 | Underfit nặng |
| `0,1` | 1,0 | 0,9961 | 0,9304 | 0,9961 | 0,9332 | +0,0629 | 0,9847 | 5.325 (58,2%) | 2.923,0 | 368,14 | Overfit nặng |
| `0,1` | 10,0 | 1,0000 | 0,9335 | 1,0000 | 0,9361 | +0,0639 | 0,9846 | 5.375 (58,8%) | 3.552,2 | 360,66 | Overfit nặng |
| `0,1` | 100,0 | 1,0000 | 0,9335 | 1,0000 | 0,9361 | +0,0639 | 0,9846 | 5.375 (58,8%) | 3.650,2 | 355,45 | Overfit nặng |

![Chẩn đoán Overfitting và Regularization của SVM RBF theo C và gamma](../outputs/figures/fig_2_4_group3_svm_c_gamma_regularization.png)

*Hình 4.15. Heatmap Validation F1-score (trên trái), Heatmap khoảng cách Overfit & phân vùng chẩn đoán (trên phải), đường cong học Train–Val F1 (dưới trái) và mối liên hệ tỷ lệ Support Vectors (`%SV`) với độ trễ suy luận theo $(C, \gamma)$ (dưới phải).*

Bảng 4.11 và Hình 4.15 minh họa trực quan và chính xác ba trạng thái kinh điển của `SVM Kernel RBF`:
1. **Vùng Underfit ($C = 0,1$)**: Hiệu chỉnh mạnh làm lề mềm quá rộng, khiến nhiều mẫu rơi vào vùng biên (`31,2% – 31,4%` mẫu train trở thành Support Vectors với $\gamma \in \{0,01; \text{scale}\}$), `Val F1` dừng ở `0,9322 – 0,9345`. Đặc biệt tại `(C=0,1, γ=0,1)`, hạt nhân quá hẹp kết hợp phạt nhỏ khiến tới **74,5% tập train (`6.807` SV)** bị kéo làm véc-tơ hỗ trợ, `Val F1` rơi xuống `0,8412` và độ trễ lên tới `464,2 µs/URL`.
2. **Vùng Tối ưu (`C = 10, γ = scale ≈ 0,0123`)**: Mô hình đạt đỉnh hiệu năng toàn dự án với **`Val F1 = 0,9632`**, **`Val Accuracy = 0,9633`** và **`Val ROC-AUC = 0,9895`**, trong khi số Support Vectors thu gọn chỉ còn **`1.549` mẫu (`16,94%` tập train)** — giảm gần một nửa so với mức $C = 0,1$, qua đó rút ngắn đồng thời cả thời gian huấn luyện (`~0,69s`) và thời gian suy luận (`~98–106 µs/URL`).
3. **Vùng Overfit ($C = 100$ hoặc $\gamma = 0,1$)**:
   - Giữ $\gamma = \text{scale}$ và tăng $C = 100$ đẩy `Train F1` lên `0,9995` nhưng `Val F1` giảm còn `0,9568` (`Gap` mở rộng từ `+0,0277` lên `+0,0427`).
   - Tăng mạnh độ cục bộ lên **$\gamma = 0,1$** (gấp ~8 lần $\gamma_{\text{scale}}$ trên không gian 81D) khiến giá trị $\exp(-0,1 \|\mathbf{x}-\mathbf{x}_i\|^2)$ suy giảm cực nhanh theo khoảng cách: `Train F1` chạm trần tuyệt đối **`1,0000`** nhưng `Val F1` tụt mạnh `-2,71%` xuống **`0,9361`** (`Gap = +0,0639`). Nghiêm trọng hơn về mặt kỹ thuật, mô hình buộc phải lưu tới **`5.375` Support Vectors (`58,8%` toàn bộ tập huấn luyện)** làm thời gian suy luận phình to gấp **3,6 lần** (`355,5 µs/URL`).

#### (b) Đối sánh `SVM RBF` vs. `SVM Linear` qua 04 Không gian đặc trưng & 03 Tỷ lệ chia

**Bảng 4.12.** *So sánh hiệu năng và chi phí tính toán của `SVM RBF (Tuned: C=10, γ=scale)` đối chứng `SVM Linear (C=1)` trên 04 không gian đặc trưng (`4:1`) và độ ổn định qua 03 tỷ lệ chia (`4:1`, `7:3`, `6:4`).*

| Kịch bản chia | Không gian đặc trưng | Mô hình | Train F1 | Val F1 | Gap (`Tr−Val`) | Val Acc | Recall | FPR | ROC-AUC | PR-AUC | `#SV` (`%Train`) | Suy luận (µs/URL) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4:1`** | Full 81D (Tường lửa sâu) | SVM Linear (`C=1`) | 0,9508 | 0,9350 | +0,0158 | 0,9353 | 0,9309 | 0,0604 | 0,9805 | 0,9802 | *(w·x+b)* | **0,13** |
| **`4:1`** | Full 81D (Tường lửa sâu) | **SVM RBF (Tuned)** | 0,9909 | **0,9632** | +0,0277 | **0,9633** | **0,9624** | **0,0359** | **0,9895** | **0,9881** | 1.549 (16,9%) | 98,14 |
| **`4:1`** | PCA 90% (52D) | SVM Linear (`C=1`) | 0,9464 | 0,9327 | +0,0137 | 0,9326 | 0,9335 | 0,0682 | 0,9781 | 0,9766 | *(w·x+b)* | **0,12** |
| **`4:1`** | PCA 90% (52D) | **SVM RBF (Tuned)** | 0,9820 | **0,9552** | +0,0268 | **0,9554** | 0,9519 | 0,0411 | **0,9876** | 0,9843 | 1.545 (16,9%) | 90,67 |
| **`4:1`** | Factor Analysis (27D) | SVM Linear (`C=1`) | 0,9348 | 0,9216 | +0,0132 | 0,9217 | 0,9204 | 0,0770 | 0,9725 | 0,9704 | *(w·x+b)* | **0,10** |
| **`4:1`** | Factor Analysis (27D) | **SVM RBF (Tuned)** | 0,9794 | **0,9506** | +0,0289 | **0,9506** | 0,9510 | 0,0499 | **0,9849** | 0,9813 | 1.497 (16,4%) | 88,15 |
| **`4:1`** | URL-Only (55D – Sớm) | SVM Linear (`C=1`) | 0,8469 | 0,8437 | +0,0032 | 0,8491 | 0,8145 | 0,1164 | 0,9369 | 0,9389 | *(w·x+b)* | **0,14** |
| **`4:1`** | URL-Only (55D – Sớm) | **SVM RBF (Tuned)** | 0,9337 | **0,9040** | +0,0298 | **0,9042** | **0,9020** | **0,0936** | **0,9664** | **0,9669** | 2.648 (29,0%) | 164,93 |
| **`7:3`** | Full 81D | **SVM RBF (Tuned)** | 0,9920 | **0,9620** | +0,0300 | **0,9621** | 0,9592 | 0,0350 | 0,9892 | 0,9879 | 1.410 (17,6%) | 92,04 |
| **`7:3`** | URL-Only (55D) | **SVM RBF (Tuned)** | 0,9332 | **0,9044** | +0,0288 | **0,9046** | 0,9020 | 0,0927 | 0,9676 | 0,9686 | 2.378 (29,7%) | 166,84 |
| **`6:4`** | Full 81D | **SVM RBF (Tuned)** | 0,9920 | **0,9594** | +0,0326 | **0,9595** | 0,9563 | 0,0372 | 0,9891 | 0,9878 | 1.288 (18,8%) | 81,74 |
| **`6:4`** | URL-Only (55D) | **SVM RBF (Tuned)** | 0,9322 | **0,9046** | +0,0276 | **0,9051** | 0,9003 | 0,0901 | 0,9654 | 0,9664 | 2.100 (30,6%) | 123,23 |

Các kết luận thực nghiệm nổi bật từ Bảng 4.12:
- **Ưu thế áp đảo của hạt nhân phi tuyến RBF so với siêu phẳng tuyến tính**: Trên `Full 81D (4:1)`, `SVM RBF` nâng `Val F1` từ `0,9350` (`SVM Linear`) lên **`0,9632`** (`+2,82%`), kéo tỷ lệ báo động giả `FPR` giảm gần một nửa từ `6,04%` xuống chỉ còn **`3,59%`** (`41` ca FP thay vì `69` ca) và giảm lỗi bỏ lọt `FN` từ `79` xuống **`43` ca**. Đặc biệt trong bài toán khó hơn là phát hiện sớm **`URL-Only (55D)`**, `SVM RBF` vượt `SVM Linear` tới **`+6,03%` F1** (`0,9040` vs. `0,8437`) và `+2,95%` ROC-AUC (`0,9664` vs. `0,9369`), chứng minh mối quan hệ giữa các đặc trưng cấu trúc chuỗi URL (độ dài, tỷ lệ số, số subdomain, từ khóa giả mạo...) mang tính phi tuyến rất cao.
- **Sức chịu đựng vượt trội trước Giảm chiều**: Khi giảm `36%` chiều qua `PCA 90% (52D)` hay nén sâu `67%` chiều qua `Factor Analysis (27D)`, `SVM RBF` chỉ giảm nhẹ `0,80% – 1,26% F1` (đạt **`0,9552`** và **`0,9506`**) — vẫn vượt xa mọi mô hình tuyến tính và cây quyết định trên đủ 81 chiều gốc, đồng thời giảm số SV và cải thiện tốc độ suy luận `~8–10%`.
- **Phân tích theo nhóm biến thực tế (`URL-Only` vs. `Full`)**: Bổ sung 26 đặc trưng HTML + External giúp `SVM RBF` tăng thêm **`+5,92%` F1** (`0,9040` $\rightarrow$ `0,9632`), cắt giảm `FPR` từ `9,36%` xuống `3,59%`, đồng thời giảm mạnh số Support Vectors từ `2.648` (`29,0%`) xuống `1.549` (`16,9%`) — nhờ ranh giới hai lớp tách bạch hơn rõ rệt nên độ trễ suy luận trên `Full 81D` (`98,1 µs/URL`) thậm chí **nhanh hơn 1,7 lần** so với `URL-Only 55D` (`164,9 µs/URL`)!
- **Ổn định vững chắc qua cả 03 tỷ lệ chia**: Dù giảm lượng dữ liệu huấn luyện từ 80% (`4:1`) xuống 60% (`6:4`), `SVM RBF Full 81D` chỉ biến động rất nhỏ (`Val F1: 0,9632 → 0,9620 → 0,9594`; `ROC-AUC: 0,9895 → 0,9892 → 0,9891`).

#### (c) Tương quan Dự đoán – Thực tế, Phân tích Biên `decision_function(X)` và Đánh đổi Tốc độ (Mục 2.4b)

![Ma trận nhầm lẫn SVM qua các không gian đặc trưng](../outputs/figures/fig_2_4_group3_svm_confusion_matrices.png)

*Hình 4.16. Ma trận nhầm lẫn trên tập Validation `4:1` (`2.286` mẫu) của `SVM RBF Tuned` (`Full 81D`, `PCA 90%`, `URL-Only`) đối chứng `SVM Linear (Full 81D)`.*

![Đường cong ROC-AUC và Precision-Recall của Nhóm 3](../outputs/figures/fig_2_4_group3_svm_roc_pr_curves.png)

*Hình 4.17. Đường cong ROC-AUC (trái) và Precision–Recall (phải) tính trực tiếp từ giá trị hàm quyết định `decision_function(X)` của các cấu hình SVM (Validation `4:1`).*

![Phân phối giá trị hàm quyết định và biên phân tách của SVM](../outputs/figures/fig_2_4_group3_svm_decision_margin.png)

*Hình 4.18. Phân phối giá trị hàm quyết định $f(\mathbf{x}) = \text{decision\_function}(\mathbf{x})$ tách theo 2 lớp thực tế (`Legitimate` xanh dương vs. `Phishing` đỏ) kèm vùng biên mềm $|f(\mathbf{x})| \le 1$ (nền vàng).*

![Đánh đổi hiệu năng và tốc độ suy luận của SVM](../outputs/figures/fig_2_4_group3_svm_deployment_tradeoff.png)

*Hình 4.19. So sánh hiệu năng `Val F1` / `ROC-AUC` (trái) và chi phí độ trễ suy luận (µs/URL trên thang log) gắn với số Support Vectors (phải) giữa `SVM RBF` và `SVM Linear`.*

**Bảng 4.13.** *Thống kê định lượng biên phân tách `decision_function(X)` và hồ sơ 4 nhóm kết quả (`TN/FP/FN/TP`) của `SVM RBF Tuned (Full 81D)` trên tập Validation `4:1`.*

| Cấu hình mô hình / Nhóm kết quả | Số mẫu (`% Val`) | Trung bình $f(\mathbf{x})$ | Trung vị $f(\mathbf{x})$ | Trong biên $\|f(\mathbf{x})\| \le 1$ | Độ tách lớp $\Delta\mu$ (Cohen's $d$) | Đặc trưng tiêu biểu (`PageRank` / `GIndex` / `Hyperlinks`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SVM RBF Tuned – Full (81D)** | 2.286 (100%) | Legit `-2,05` / Phish `+1,74` | `-2,13` / `+1,72` | **16,75%** | **3,78 (`d = 3,60`)** | Tách lớp rộng & sạch nhất |
| **SVM Linear (C=1) – Full (81D)** | 2.286 (100%) | Legit `-1,40` / Phish `+1,93` | `-1,39` / `+1,57` | 29,53% | 3,33 (`d = 2,11`) | Tỷ lệ mẫu trong biên gấp 1,76× RBF |
| **SVM RBF Tuned – URL-Only (55D)** | 2.286 (100%) | Legit `-1,38` / Phish `+1,51` | `-1,49` / `+1,43` | 25,46% | 2,89 (`d = 2,72`) | Vùng giao thoa mở rộng do thiếu HTML/Ext |
| $\hookrightarrow$ `TN` (Legit đúng – Full RBF) | 1.102 (48,21%) | `-2,1522` | `-2,1697` | 13,25% | — | PR=`4,58` / GI=`0,18` / Links=`142,7` |
| $\hookrightarrow$ `FP` (Chặn nhầm – Full RBF) | **41** (1,79%) | `+0,7495` | `+0,6338` | **80,49%** | — | PR=`2,68` / GI=`0,61` / Links=`34,5` |
| $\hookrightarrow$ `FN` (Bỏ lọt – Full RBF) | **43** (1,88%) | `-0,7842` | `-0,6795` | **65,12%** | — | PR=`2,77` / GI=`0,26` / Links=`90,8` |
| $\hookrightarrow$ `TP` (Phishing đúng – Full RBF) | 1.100 (48,12%) | `+1,8335` | `+1,7531` | 16,00% | — | PR=`1,84` / GI=`0,92` / Links=`30,3` |

1. **Giải thích phân phối biên `decision_function(X)` và bản chất lỗi (Hình 4.18 & Bảng 4.13)**:
   - Hạt nhân RBF kéo dãn mạnh khoảng cách giữa hai phân phối điểm quyết định: chỉ **`16,75%`** mẫu validation rơi vào vùng biên mềm $|f(\mathbf{x})| \le 1$ (so với `29,53%` của `SVM Linear`), đạt chỉ số tách lớp chuẩn hóa **Cohen's $d = 3,60$** (cao hơn `1,7` lần so với `2,11` của `SVM Linear`).
   - Đáng chú ý nhất là **80,49% các ca chặn nhầm (`FP`) và 65,12% các ca bỏ lọt (`FN`) đều tập trung ngay bên trong dải biên mềm $|f(\mathbf{x})| \le 1$** (`median FP = +0,63`, `median FN = -0,68`). Điều này có giá trị vận hành rất lớn: tường lửa có thể thiết lập chính sách **vùng xám (grey-zone triage)** — tự động chặn khi $f(\mathbf{x}) > +1$, tự động cho qua khi $f(\mathbf{x}) < -1$, và chỉ gửi cảnh báo mềm/kiểm duyệt sandbox cho các URL nằm trong dải $|f(\mathbf{x})| \le 1$.
   - Kiểm tra chi tiết các ca lỗi tự tin ngoài biên (`classification_member3_svm_error_cases.csv`) cho thấy lỗi còn sót lại chủ yếu xuất phát từ **giới hạn vốn có của bộ đặc trưng** chứ không phải do mô hình yếu: các ca `FP` như `http://dick-of.cubehost.ru/archive/2015/1.php?n=25&id=128520` (`score = +2,55`) hay `http://www.tetraining.net/r/infofile/home.html` (`score = +2,04`) là trang hợp pháp nhỏ có `page_rank = 0`, chưa được Google lập chỉ mục (`google_index = 1`) và gần như không có hyperlink (`0–1` links); ngược lại các ca `FN` như `http://www.progarchives.com/album.asp?id=61737` (`score = -2,10`, `domain_age = 6.678` ngày, `page_rank = 5`, `143` hyperlinks) hay `https://vk.youhack.info` (`score = -1,89`, `417` hyperlinks) là các tên miền lâu năm có uy tín cao bị tin tặc chiếm quyền (compromised domains) hoặc URL ngắn (`23–26` ký tự) không mang dấu hiệu `phish_hints`.
2. **Đánh đổi cốt lõi khi triển khai thực tế: Độ chính xác đỉnh cao vs. Tốc độ suy luận (Hình 4.19)**:
   - Dù dẫn đầu tuyệt đối về độ chính xác (`96,33%`), **`SVM Kernel RBF` có độ trễ suy luận cao hơn từ `200` đến `750` lần** so với các mô hình tuyến tính/cây quyết định: trên `Full 81D`, `SVM RBF` tốn **`98,14 µs/URL`** (thông lượng ~`10.189` URL/giây, do phải tính hàm mũ trên `1.549` Support Vectors trong 81 chiều), so với `0,13 µs/URL` của `SVM Linear` (~`7,87` triệu URL/giây), `0,30 µs/URL` của `Decision Tree Pruned` và `0,52 µs/URL` của `Logistic Regression L2`.
   - Ngoài ra, khi dữ liệu huấn luyện trong thực tế mở rộng lên hàng trăm nghìn hoặc hàng triệu URL, số Support Vectors $n_{SV}$ tăng tuyến tính theo $n$, kéo theo cả bộ nhớ lưu trữ mô hình lẫn thời gian suy luận $O(n_{SV} \cdot d)$ phình lớn. Do đó, `SVM RBF` **không phù hợp để nhúng trực tiếp vào tiện ích trình duyệt phía máy khách**, mà phát huy tối đa sức mạnh khi đặt tại **tầng kiểm tra sâu trên tường lửa/proxy doanh nghiệp** (nơi lưu lượng ~10.000 URL/giây trên một lõi CPU là hoàn toàn dư sức đáp ứng, và có thể song song hóa theo batch/đa lõi).

---

### 4.3.7. Tổng hợp đối sánh 04 mô hình phân loại chủ lực (Nhóm 1, 2, 3 – Toàn dự án)

Để đánh giá công bằng và toàn diện theo yêu cầu Mục 2.4, Bảng 4.14 hợp nhất kết quả đại diện đã hiệu chỉnh của cả **04 mô hình chủ lực** thuộc 03 nhóm (`Gaussian Naïve Bayes`, `Decision Tree Pruned`, `Logistic Regression L2`, `SVM Kernel RBF`) trên cùng các tập chia phân tầng từ `outputs/tables/summary_all_classifiers.csv`.

**Bảng 4.14.** *Bảng tổng hợp đối sánh 04 mô hình chủ lực (Kịch bản chuẩn `4:1` và trung bình $\pm$ độ lệch chuẩn qua đủ 03 tỷ lệ `4:1`, `7:3`, `6:4`).*

| Không gian đặc trưng | Nhóm | Mô hình | Cách tiếp cận | Train F1 (`4:1`) | Val F1 (`4:1`) | Overfit (`Tr−Val`) | Val Acc (`4:1`) | Precision | Recall | FPR | ROC-AUC (`4:1`) | Val F1 TB ± SD (3 tỷ lệ) | Suy luận TB (µs/URL) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gốc Full (81D)** | N1 | Gaussian NB | Sinh – Phi tuyến | 0,6600 | 0,6715 | -0,0115 | 0,7428 | 0,9289 | 0,5258 | 0,0402 | 0,9260 | `0,6719 ± 0,0015` | 1,31 |
| **Gốc Full (81D)** | N1 | Decision Tree | Phân biệt – Phi tuyến | 0,9432 | 0,9285 | +0,0147 | 0,9287 | 0,9313 | 0,9256 | 0,0682 | 0,9665 | `0,9295 ± 0,0029` | **0,37** |
| **Gốc Full (81D)** | N2 | Logistic Reg L2 | Phân biệt – Tuyến tính | 0,9509 | 0,9372 | +0,0137 | 0,9374 | 0,9409 | 0,9335 | 0,0586 | 0,9803 | `0,9407 ± 0,0025` | **0,51** |
| **Gốc Full (81D)** | N3 | **SVM Kernel RBF** | Phân biệt – Phi tuyến lề | 0,9909 | **0,9632** | +0,0277 | **0,9633** | **0,9641** | **0,9624** | **0,0359** | **0,9895** | **`0,9615 ± 0,0016`** | 90,64 |
| **PCA 90% (52D)** | N1 | Gaussian NB | Sinh – Phi tuyến | 0,6027 | 0,6134 | -0,0106 | 0,7038 | 0,8832 | 0,4698 | 0,0621 | 0,8790 | `0,6263 ± 0,0184` | 0,89 |
| **PCA 90% (52D)** | N1 | Decision Tree | Phân biệt – Phi tuyến | 0,9238 | 0,8935 | +0,0304 | 0,8937 | 0,8954 | 0,8915 | 0,1041 | 0,9407 | `0,8970 ± 0,0039` | **0,17** |
| **PCA 90% (52D)** | N2 | Logistic Reg L2 | Phân biệt – Tuyến tính | 0,9461 | 0,9302 | +0,0159 | 0,9300 | 0,9278 | 0,9326 | 0,0726 | 0,9783 | `0,9353 ± 0,0039` | **0,42** |
| **PCA 90% (52D)** | N3 | **SVM Kernel RBF** | Phân biệt – Phi tuyến lề | 0,9820 | **0,9552** | +0,0268 | **0,9554** | **0,9586** | **0,9519** | **0,0411** | **0,9876** | **`0,9552 ± 0,0018`** | 84,26 |
| **FA 1/3 (27D)** | N1 | Gaussian NB | Sinh – Phi tuyến | 0,6517 | 0,6681 | -0,0163 | 0,7266 | 0,8500 | 0,5503 | 0,0971 | 0,8624 | `0,6594 ± 0,0062` | 0,45 |
| **FA 1/3 (27D)** | N1 | Decision Tree | Phân biệt – Phi tuyến | 0,9189 | 0,9023 | +0,0167 | 0,9020 | 0,8999 | 0,9046 | 0,1006 | 0,9352 | `0,8971 ± 0,0058` | **0,25** |
| **FA 1/3 (27D)** | N2 | Logistic Reg L2 | Phân biệt – Tuyến tính | 0,9349 | 0,9223 | +0,0125 | 0,9226 | 0,9252 | 0,9195 | 0,0744 | 0,9728 | `0,9275 ± 0,0038` | **0,15** |
| **FA 1/3 (27D)** | N3 | **SVM Kernel RBF** | Phân biệt – Phi tuyến lề | 0,9794 | **0,9506** | +0,0289 | **0,9506** | **0,9502** | **0,9510** | **0,0499** | **0,9849** | **`0,9521 ± 0,0011`** | 78,77 |
| **URL-Only (55D)** | N1 | Gaussian NB | Sinh – Phi tuyến | 0,6315 | 0,6357 | -0,0042 | 0,7222 | 0,9233 | 0,4847 | 0,0402 | 0,8666 | `0,6399 ± 0,0031` | 0,85 |
| **URL-Only (55D)** | N1 | Decision Tree | Phân biệt – Phi tuyến | 0,8785 | 0,8710 | +0,0076 | 0,8683 | 0,8538 | 0,8889 | 0,1522 | 0,9293 | `0,8704 ± 0,0016` | **0,17** |
| **URL-Only (55D)** | N2 | Logistic Reg L2 | Phân biệt – Tuyến tính | 0,8485 | 0,8439 | +0,0046 | 0,8482 | 0,8685 | 0,8206 | 0,1242 | 0,9367 | `0,8493 ± 0,0038` | **0,24** |
| **URL-Only (55D)** | N3 | **SVM Kernel RBF** | Phân biệt – Phi tuyến lề | 0,9337 | **0,9040** | +0,0298 | **0,9042** | **0,9060** | **0,9020** | **0,0936** | **0,9664** | **`0,9043 ± 0,0002`** | 151,67 |

![Đối sánh tổng hợp F1, ROC-AUC, Overfit và độ ổn định 4 mô hình](../outputs/figures/fig_2_4_summary_all_classifiers_f1_auc.png)

*Hình 4.20. So sánh tổng hợp 04 mô hình chủ lực về Validation F1-score (trên trái), ROC-AUC (trên phải), khoảng cách Overfitting trên Full 81D (dưới trái) và độ ổn định qua 03 tỷ lệ chia `4:1`, `7:3`, `6:4` (dưới phải).*

![Đường biên Pareto đánh đổi độ chính xác và tốc độ suy luận 2 tầng](../outputs/figures/fig_2_4_summary_accuracy_latency_2tier.png)

*Hình 4.21. Đường biên Pareto đánh đổi Độ chính xác (F1) vs. Tốc độ suy luận (µs/URL, thang log – trái) và đối chiếu Recall / Specificity (1−FPR) phục vụ thiết kế Kiến trúc Triển khai Lai 2 Tầng (phải).*

Tổng hợp từ Bảng 4.14 cùng Hình 4.20 – 4.21 rút ra bốn nhận định xuyên suốt dự án:
1. **Tiếp cận Phân biệt (Discriminative) vượt xa tiếp cận Sinh (Generative)**: `Gaussian Naïve Bayes` dù có `ROC-AUC = 0,926` nhưng `Recall` chỉ đạt `52,6%` (`Val F1 = 0,6715`, chịu **Underfitting** cấu trúc) vì giả định độc lập có điều kiện và phân phối chuẩn bị vi phạm nặng bởi các biến đếm lệch phải và đa cộng tuyến trong URL/HTML. Trong khi đó, cả ba mô hình phân biệt đều đạt `Val F1 > 0,928` trên `Full 81D`.
2. **Thứ hạng nhất quán giữa các không gian và tỷ lệ chia**: Trên cả 03 tỷ lệ `4:1`, `7:3`, `6:4` (độ lệch chuẩn SD chỉ `0,0011 – 0,0039`), thứ hạng sức mạnh phân loại hoàn toàn ổn định: **`SVM Kernel RBF` (`0,9615`) > `Logistic Regression L2` (`0,9407`) > `Decision Tree Pruned` (`0,9295`) >> `Gaussian Naïve Bayes` (`0,6719`)**.
3. **Khác biệt phản ứng trước Giảm chiều (`PCA 90%` & `FA 1/3`)**: `Decision Tree` chịu suy giảm mạnh nhất khi chiếu PCA (`-3,50%` F1 trên `4:1`) vì thuật toán phân tách vuông góc theo từng trục đơn lẻ — khi PCA xoay hệ tọa độ thành tổ hợp tuyến tính, cây mất các ngưỡng cắt trực tiếp rõ nghĩa như `google_index <= 0,5`. Ngược lại, `Logistic Regression` (`-0,70%` F1) và `SVM RBF` (`-0,80%` F1) bất biến với phép xoay trực giao nên gần như giữ nguyên độ chính xác sau khi cắt bỏ 36% số chiều.
4. **Đường biên Pareto xác nhận không có một mô hình "tối ưu mọi mặt"**: Hình 4.21 chỉ rõ sự tách biệt thành 02 cụm tối ưu trên đường biên Pareto — **`Decision Tree Pruned` / `Logistic Regression L2` (`URL-Only`)** ở góc cực nhanh (`0,17 – 0,24 µs/URL`, tức trên `4 – 5` triệu URL/giây) và **`SVM Kernel RBF` (`Full 81D`)** ở góc cực chính xác (`Recall = 96,24%`, `Specificity = 96,41%`, `F1 = 0,9632`, `~90,6 µs/URL`). Đây chính là cơ sở khoa học trực tiếp cho kiến trúc phòng thủ 2 tầng trình bày ở Chương 5.

---

## 4.4. Thực nghiệm chuyển đổi sang bài toán Hồi quy trên giá trị hàm quyết định (Mục 2.4c)

### 4.4.1. Thiết lập bài toán và kiểm soát chống rò rỉ dữ liệu

Theo yêu cầu Mục 2.4(c), pipeline `scripts/run_pipeline.py --stage regress` (`src/regression_bridge/score_regression.py`) thực hiện chuyển đổi bài toán phân loại sang bài toán hồi quy như sau:
1. **Sinh biến mục tiêu liên tục không rò rỉ**: Trên từng phép chia phân tầng (`4:1`, `7:3`, `6:4`), bộ phân loại nguồn **`SVM RBF (C=10, γ=scale)`** được huấn luyện **chỉ trên tập `train`**, sau đó tính điểm hàm quyết định $y_{\text{score}} = f_{\text{SVM}}(\mathbf{x}) = \text{decision\_function}(\mathbf{x})$ cho cả tập `train` và tập `test/validation` (tuyệt đối không sử dụng nhãn thật `y_val` khi tạo $y_{\text{score, test}}$). Bảng 4.15 tóm tắt đặc trưng thống kê của biến mục tiêu $y_{\text{score}}$.
2. **Hai trường hợp không gian đầu vào bắt buộc**:
   - **Trường hợp A (`Full_Raw_Scaled`, `81D`)**: Giữ nguyên toàn bộ `81` đặc trưng đã chuẩn hóa.
   - **Trường hợp B (`PCA_1_3_Dim`, `27D`)**: Dùng `compute_one_third_dim(81) = 27` (giảm về đúng `1/3` số chiều ban đầu bằng `PCA` chỉ `fit` trên tập `train`, bảo tồn **`66,19% – 66,30%`** tổng phương sai đầu vào).
3. **Lựa chọn siêu tham số tối ưu**: Khảo sát lưới trên `split_4_1` (`regression_bridge_hyperparam_sweep.csv`) với `Ridge` ($\alpha \in \{0,01;\; 0,1;\; 1;\; 10;\; 100;\; 1000\}$) và `K-NN Regressor` ($k \in \{3, 5, 7, 11, 15, 25\}$, `weights ∈ {distance, uniform}`) xác định cấu hình đạt `Test RMSE` nhỏ nhất là **`Ridge (alpha = 100)`** và **`K-NN Regressor (k = 5, weights = "distance")`**.

**Bảng 4.15.** *Thống kê biến mục tiêu liên tục $y_{\text{score}} = f_{\text{SVM}}(\mathbf{x})$ sinh từ `SVM RBF (C=10, γ=scale)` qua 03 tỷ lệ chia.*

| Tỷ lệ chia | Số mẫu Train / Test | `#SV` của SVM nguồn | `Val F1` / `ROC-AUC` SVM nguồn | Mean ± Std (`Train`) | Mean ± Std (`Test`) | Khoảng `[Min; Max]` (`Test`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4:1`** | 9.143 / 2.286 | 1.549 | 0,9632 / 0,9895 | `-0,1714 ± 2,1815` | `-0,1565 ± 2,1638` | `[-5,4765; +4,9643]` |
| **`7:3`** | 8.000 / 3.429 | 1.410 | 0,9620 / 0,9892 | `-0,1965 ± 2,1883` | `-0,1814 ± 2,1863` | `[-5,5606; +4,9062]` |
| **`6:4`** | 6.857 / 4.572 | 1.288 | 0,9594 / 0,9891 | `-0,1836 ± 2,1287` | `-0,1836 ± 2,1317` | `[-5,3824; +4,9614]` |

### 4.4.2. Kết quả định lượng: `Ridge Regression` vs. `K-NN Regressor` trên Dữ liệu gốc vs. `1/3` số chiều

**Bảng 4.16.** *Kết quả hồi quy xấp xỉ hàm quyết định `SVM RBF` qua 03 tỷ lệ chia và 02 không gian đầu vào (nguồn: `outputs/tables/regression_bridge_results.csv`).*

| Tỷ lệ chia | Không gian (`EVR`) | Mô hình hồi quy | Train MAE | Train RMSE | Train $R^2$ | Test MAE | Test MSE | Test RMSE | Test $R^2$ | Khớp dấu SVM | `F1` suy diễn | Suy luận (µs/URL) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4:1`** | Full 81D (100%) | Ridge (`alpha=100`) | 0,6540 | 0,8534 | 0,8470 | 0,6826 | 0,8005 | 0,8947 | 0,8290 | 93,09% | 0,9163 | 0,24 |
| **`4:1`** | Full 81D (100%) | **K-NN (`k=5, dist`)** | 0,0000* | 0,0000* | 1,0000* | 0,4617 | 0,4517 | 0,6721 | **0,9035** | 95,54% | **0,9419** | 20,98 |
| **`4:1`** | PCA 1/3 – 27D (66,2%) | Ridge (`alpha=100`) | 0,8965 | 1,1428 | 0,7256 | 0,8888 | 1,3277 | 1,1523 | 0,7164 | 91,78% | 0,9010 | **0,07** |
| **`4:1`** | PCA 1/3 – 27D (66,2%) | **K-NN (`k=5, dist`)** | 0,0000* | 0,0000* | 1,0000* | **0,4554** | **0,4391** | **0,6627** | **0,9062** | **95,84%** | 0,9407 | 13,15 |
| **`7:3`** | Full 81D (100%) | Ridge (`alpha=100`) | 0,6626 | 0,8613 | 0,8451 | 0,6679 | 0,7678 | 0,8762 | 0,8394 | 93,50% | 0,9227 | 0,25 |
| **`7:3`** | Full 81D (100%) | **K-NN (`k=5, dist`)** | 0,0000* | 0,0000* | 1,0000* | 0,4696 | 0,4687 | 0,6846 | **0,9019** | 95,77% | **0,9437** | 17,78 |
| **`7:3`** | PCA 1/3 – 27D (66,2%) | Ridge (`alpha=100`) | 0,9206 | 1,1710 | 0,7137 | 0,8970 | 1,3444 | 1,1595 | 0,7187 | 91,69% | 0,8984 | **0,09** |
| **`7:3`** | PCA 1/3 – 27D (66,2%) | **K-NN (`k=5, dist`)** | 0,0000* | 0,0000* | 1,0000* | 0,4700 | 0,4641 | **0,6812** | **0,9029** | **96,09%** | 0,9418 | 10,62 |
| **`6:4`** | Full 81D (100%) | Ridge (`alpha=100`) | 0,6418 | 0,8350 | 0,8461 | 0,6440 | 0,7061 | 0,8403 | 0,8446 | 93,68% | 0,9228 | 0,16 |
| **`6:4`** | Full 81D (100%) | **K-NN (`k=5, dist`)** | 0,0000* | 0,0000* | 1,0000* | **0,4630** | **0,4509** | **0,6715** | **0,9008** | 95,01% | **0,9377** | 13,93 |
| **`6:4`** | PCA 1/3 – 27D (66,3%) | Ridge (`alpha=100`) | 0,8898 | 1,1347 | 0,7159 | 0,8568 | 1,2290 | 1,1086 | 0,7296 | 91,73% | 0,9007 | **0,04** |
| **`6:4`** | PCA 1/3 – 27D (66,3%) | **K-NN (`k=5, dist`)** | 0,0000* | 0,0000* | 1,0000* | 0,4728 | 0,4666 | 0,6831 | 0,8973 | **95,12%** | 0,9336 | 9,19 |

*(\*Lưu ý: Với `K-NN Regressor` dùng trọng số nghịch đảo khoảng cách `weights="distance"`, khi đánh giá lại chính tập huấn luyện thì khoảng cách từ điểm $\mathbf{x}_i$ tới bản thân nó bằng $0$ nên trọng số tiến tới vô cùng, dẫn đến `Train RMSE = 0,0000` và `Train R² = 1,0000`. Khi đối chứng bằng `weights="uniform"` ở $k=5$ trên `4:1`, `Train R² = 0,9307` / `Test R² = 0,8952` trên Full 81D và `Train R² = 0,9287` / `Test R² = 0,8988` trên PCA 27D — khẳng định mức khái quát hóa thực sự vững chắc, không bị quá khớp.)*

![Biểu đồ Scatter Predicted vs Actual SVM Decision Score](../outputs/figures/fig_2_4c_predicted_vs_actual_scatter.png)

*Hình 4.22. Đối chiếu `Predicted Score vs. Actual SVM RBF Decision Score` kèm đường chuẩn $y = x$ trên tập Validation `4:1` cho `Ridge Regression` (hàng trên) và `K-NN Regressor` (hàng dưới) giữa Full 81D (trái) và PCA 1/3 – 27D (phải).*

![Phân tích phần dư Residual Plot và phân phối sai số](../outputs/figures/fig_2_4c_residual_distributions.png)

*Hình 4.23. Biểu đồ phần dư $e = f_{\text{SVM}}(\mathbf{x}) - \hat{y}_{\text{score}}$ theo giá trị dự đoán (hàng trên) và phân phối mật độ phần dư (hàng dưới) so sánh `Full 81D` và `PCA 27D`.*

![So sánh RMSE, R2 và độ nhạy siêu tham số Full 81D vs PCA 1/3](../outputs/figures/fig_2_4c_regression_1_3_dim_comparison.png)

*Hình 4.24. So sánh `Test RMSE` (trên trái) và `Test R²` (trên phải) qua 03 tỷ lệ chia `4:1`, `7:3`, `6:4`, cùng đường cong độ nhạy `Ridge alpha` (dưới trái) và `K-NN k & weights` (dưới phải).*

### 4.4.3. Giải thích bản chất toán học đằng sau các kết quả thu được

Thực nghiệm Mục 2.4(c) phát hiện hai quy luật toán học sâu sắc và cực kỳ rõ nét (Bảng 4.16 và Hình 4.22 – 4.24):

1. **Vì sao `K-NN Regressor` xấp xỉ $f_{\text{SVM}}(\mathbf{x})$ vượt trội so với `Ridge Regression`?**
   - Hàm đích cần xấp xỉ là hàm quyết định của `SVM Kernel RBF`: $f_{\text{SVM}}(\mathbf{x}) = \sum_{i \in SV} \alpha_i y_i \exp(-\gamma \|\mathbf{x} - \mathbf{x}_i\|_2^2) + b$. Bản chất hình học của $f_{\text{SVM}}(\mathbf{x})$ là **một mặt cong phi tuyến trơn được xác định cục bộ theo khoảng cách Euclid $\|\mathbf{x} - \mathbf{x}_i\|_2$**.
   - **`K-NN Regressor` (`k=5, distance`)** nội suy đầu ra bằng trung bình có trọng số nghịch đảo khoảng cách Euclid từ 5 lân cận gần nhất — tức sở hữu **thiên kiến quy nạp (inductive bias) tương đồng trực tiếp với tính cục bộ của hạt nhân Gaussian RBF**. Nhờ vậy, K-NN đạt **`Test R² = 0,9035 – 0,9062`**, **`Test RMSE = 0,6627 – 0,6721`**, phần dư hội tụ nhọn quanh `0` (Hình 4.23 dưới phải), khớp dấu phân loại với `SVM RBF` tới **`95,54% – 96,09%`** và đạt `F1` phân loại suy diễn tới `0,942 – 0,944` trong khi suy luận nhanh hơn `SVM RBF` gốc khoảng **5 đến 7 lần** (`13,2 – 21,0 µs/URL` vs. `98,1 µs/URL`).
   - Trái lại, **`Ridge Regression`** buộc phải dùng một siêu phẳng toàn cục $\mathbf{w}^\top \mathbf{x} + b$ để khớp mặt cong phi tuyến của `SVM RBF`. Do bất tương thích cấu trúc hàm, Ridge vướng **sai số xấp xỉ hệ thống (approximation bias / underfitting)**: `Test R²` bị chặn trần quanh **`0,829 – 0,845`** (`RMSE = 0,840 – 0,895`) bất kể thay đổi hệ số hiệu chỉnh $\alpha$ từ `0,01` đến `1.000` (Hình 4.24 dưới trái), và để lộ đám mây phần dư nghiêng chéo có cấu trúc trên Residual Plot (Hình 4.23 trên trái).

2. **Vì sao nén PCA còn `1/3` số chiều (`81D → 27D`, giữ `~66,2%` phương sai) lại tác động TRÁI NGƯỢC lên Ridge và K-NN?**
   - **Với `Ridge Regression` – Suy giảm mạnh (`Test R²` tụt `-0,1126` từ `0,8290 → 0,7164`, `RMSE` tăng `+28,8%` từ `0,8947 → 1,1523` trên `4:1`)**:
     Vì `PCA` là kỹ thuật không giám sát, việc giữ 27 thành phần chính đầu tiên chỉ bảo tồn `66,22%` phương sai đầu vào và loại bỏ hoàn toàn 54 chiều trực giao cuối (`PC28 – PC81`, chiếm `33,78%` phương sai). Nhiều tín hiệu quan trọng nhưng có phương sai rời rạc nhỏ (như các dấu hiệu bất thường hiếm gặp trong URL và tương tác `google_index` / `phish_hints`) bị cắt mất một phần thông tin tuyến tính. Với mô hình tuyến tính toàn cục như Ridge, mất 54 chiều đầu vào đồng nghĩa mất vĩnh viễn phần chiếu tuyến tính tương ứng nên sai số tăng vọt trên cả `Train` lẫn `Test`.
   - **Với `K-NN Regressor` – Bảo toàn và thậm chí CẢI THIỆN trên `4:1` (`RMSE: 0,6721 → 0,6627`, `R²: 0,9035 → 0,9062`) và `7:3` (`RMSE: 0,6846 → 0,6812`, `R²: 0,9019 → 0,9029`), đồng thời tăng tốc `~1,6×` (`20,98 → 13,15 µs/URL`)**:
     Đây là minh chứng thực nghiệm rõ ràng cho hiệu ứng **giảm nhẹ Lời nguyền số chiều (Curse of Dimensionality)** đối với thuật toán dựa trên khoảng cách. Trong không gian gốc `81D`, 54 chiều phương sai nhỏ (`PC28–PC81`) đóng góp lượng lớn nhiễu cộng dồn vào chuẩn Euclid $\|\mathbf{x} - \mathbf{x}_j\|_2$, làm loãng độ phân giải khi tìm $k$ lân cận thực sự tương đồng. Phép chiếu `PCA 27D` đóng vai trò **bộ lọc khử nhiễu hình học (denoising subspace)**, bảo toàn cấu trúc lân cận chủ đạo nên `K-NN` đạt `Test R²` cao hơn trên **mọi mức $k \in \{3, 5, 7, 11, 15, 25\}$ và cả hai chế độ trọng số `distance` / `uniform`** (Hình 4.24 dưới phải), trong khi chỉ tốn `1/3` chi phí lưu trữ vector và giảm ~37% thời gian suy luận.

---

# CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 5.1. Tổng kết các kết quả đạt được

Dự án đã thiết kế và thực thi trọn vẹn một quy trình Học máy chuẩn mực, có khả năng tái lập hoàn toàn (`random_state=42`, Zero Data Leakage, kiểm chứng tự động qua `23/23` unit tests) cho bài toán **Nhận diện sớm trang web lừa đảo (Web Page Phishing Detection)** trên bộ dữ liệu 11.430 trang web (89 trường). Các đóng góp chính của nhóm gồm:

1. **Tiền xử lý và Giảm chiều dữ liệu (Mục 2.1 & 2.2)**: Làm sạch dữ liệu còn `11.429` mẫu × `81` đặc trưng hoạt động (`55` URL, `19` HTML, `7` External), xử lý bảo toàn ngữ nghĩa cho giá trị âm `-1` trong `domain_age` (`16,07%`) và `domain_registration_length`, chuẩn hóa `StandardScaler` không rò rỉ trên đủ 03 tỷ lệ phân tầng (`4:1`, `7:3`, `6:4`). Thực nghiệm `PCA` và `Factor Analysis` (+ `t-SNE 2D`) cho thấy dữ liệu có cấu trúc phân tán đa chiều (`27` chiều ≈ `1/3` chiều giữ `66,2%` phương sai; `52` chiều giữ `90,3%` phương sai), đồng thời các cụm lớp trên 2D đan xen phi tuyến mạnh.
2. **Phân cụm không giám sát và Phát hiện URL ngoại lai (Mục 2.3)**: Khi nén bằng `PCA 6D`, `K-Means` ($k=3$) tăng `Silhouette` gấp `3,4` lần (`0,0648 → 0,2206`) và đạt độ thuần khiết `Purity = 78,56%`. Đặc biệt, **`DBSCAN` (`eps=2,0, min_samples=20`)** trên `PCA 6D` tách được cụm nhiễu ngoại lai (`Cluster -1`) gồm `807` URL dị biệt (`7,06%` tập dữ liệu) với **tỷ lệ chứa `Phishing` lên tới `94,80%`** (`765/807` mẫu) và 03 cụm vệ tinh đạt `100% Phishing` — đóng vai trò bộ cảnh báo sớm không cần nhãn rất giá trị.
3. **Phân loại có giám sát đa kịch bản trên 04 mô hình thuộc đủ 03 nhóm (Mục 2.4a, 2.4b)**:
   - Chứng minh tính vượt trội của họ **Phân biệt** (`Decision Tree`, `Logistic Regression`, `SVM RBF`) so với mô hình **Sinh** (`Gaussian Naïve Bayes`, `Val F1 = 0,6715`) trên dữ liệu bảng lệch phải và tương quan cao.
   - Chứng minh định lượng vai trò của **Regularization**: cắt tỉa `Decision Tree` (`max_depth=10, min_samples_leaf=5, ccp_alpha=0,001`) giảm `Overfit Gap` từ `+0,0654` xuống `+0,0147` và nâng `AUC` lên `0,9665`; chuẩn phạt `L1` (`C=0,1`) của `Logistic Regression` loại bỏ `28,4%` đặc trưng dư thừa mà vẫn giữ `AUC = 0,9802`; tinh chỉnh `(C=10, γ=scale)` cho `SVM RBF` tránh cả vùng Underfit (`C=0,1`) lẫn Overfit nặng (`γ=0,1`, `58,8% SV`).
   - **`SVM Kernel RBF (C=10, γ=scale)`** là mô hình đạt hiệu năng cao nhất toàn dự án trên dữ liệu đầy đủ (`Full 81D`, kịch bản `4:1`): **`Val Accuracy = 96,33%`**, **`Val F1 = 0,9632`**, **`Recall = 96,24%`**, **`FPR = 3,59%`** và **`ROC-AUC = 0,9895`** (ổn định `0,9615 ± 0,0016` qua cả 3 tỷ lệ chia). Ngược lại, **`Logistic Regression (L2)`** (`0,24 – 0,51 µs/URL`) và **`Decision Tree (Pruned)`** (`0,17 – 0,37 µs/URL`) vượt trội gấp hàng trăm lần về tốc độ suy luận và độ minh bạch.
4. **Cầu nối sang bài toán Hồi quy trên hàm quyết định `SVM RBF` (Mục 2.4c)**: Chứng minh `K-NN Regressor (k=5, distance)` xấp xỉ bề mặt phi tuyến $f_{\text{SVM}}(\mathbf{x})$ vượt trội so với `Ridge Regression` (`Test R² = 0,9062` vs. `0,8290`), đồng thời phát hiện tác động phân kỳ khi nén PCA còn `1/3` chiều (`81D → 27D`): `Ridge` giảm mạnh `-0,113 R²` do mất phương sai tuyến tính, trong khi `K-NN` cải thiện nhẹ lên `0,9062 R²` và nhanh hơn `~37%` nhờ giảm nhẹ *lời nguyền số chiều*.

---

## 5.2. Hạn chế hiện tại

Bên cạnh các kết quả định lượng tích cực, nghiên cứu ghi nhận 04 hạn chế quan trọng cần khắc phục trước khi đưa vào vận hành quy mô lớn:

1. **Độ trễ thu thập đặc trưng bên ngoài (`External`) và nội dung (`HTML/DOM`)**: Các đặc trưng mang trọng số quyết định cao nhất như `google_index`, `page_rank`, `domain_age` và `nb_hyperlinks` đòi hỏi phải tải nội dung trang web và truy vấn dịch vụ bên ngoài (WHOIS/DNS/Search Engine), dễ gây độ trễ mạng `200 – 1.500 ms` và gặp giới hạn băng thông API (rate-limiting), chưa thể chạy đồng bộ trên từng cú nhấp chuột của người dùng.
2. **Chi phí suy luận $O(n_{SV} \cdot d)$ của `SVM Kernel RBF` khi mở rộng dữ liệu**: Ở quy mô ~`9.143` mẫu huấn luyện, `SVM RBF` tốn ~`98 µs/URL` (`1.549` SV), nhưng nếu huấn luyện lại trên tập doanh nghiệp gồm `500.000+` URL, số Support Vectors tăng lên hàng chục nghìn sẽ làm thời gian huấn luyện $O(n^2 \sim n^3)$ và độ trễ suy luận tăng đáng kể.
3. **Điểm mù với trang hợp pháp lâu năm bị chiếm quyền và URL rút gọn**: Phân tích lỗi `FN` của cả `Logistic Regression` và `SVM RBF` chỉ ra các trang `phishing` cài cắm trên tên miền lâu năm có `PageRank` cao, `domain_age` hàng nghìn ngày (compromised WordPress/hosting) hoặc giấu sau dịch vụ rút gọn URL (`<= 35` ký tự) vẫn là nhóm khó phát hiện nhất khi chỉ nhìn đặc trưng dạng bảng tĩnh.
4. **Hiện tượng dịch chuyển khái niệm (*Concept Drift*) và tấn công đối kháng**: Bộ dữ liệu thu thập tại một mốc thời gian cố định; trong thực tế kẻ tấn công liên tục thay đổi cấu trúc URL, sử dụng chứng chỉ HTTPS miễn phí, tên miền mới hoặc hạ tầng đám mây uy tín (Google Forms, Firebase, GitHub Pages) khiến hiệu năng mô hình tĩnh sẽ suy giảm theo thời gian nếu không có cơ chế cập nhật định kỳ.

---

## 5.3. Đề xuất kiến trúc tích hợp thực tế 2 tầng và hướng phát triển

### 5.3.1. Kiến trúc triển khai lai 2 tầng (Browser Edge + Enterprise Firewall)

Kết hợp trực tiếp thế mạnh bổ trợ của cả ba nhóm mô hình đã thực nghiệm (đường biên Pareto ở Hình 4.21), nhóm đề xuất kiến trúc phòng thủ **Lai 2 Tầng (Two-Tier Hybrid Defense Architecture)** nhằm đạt đồng thời **tốc độ tức thời của trình duyệt** và **độ chính xác `> 96%` của tường lửa**:

**Bảng 5.1.** *Thiết kế vận hành Kiến trúc Phòng thủ Chống Phishing Lai 2 Tầng đề xuất.*

| Tầng phòng thủ | Vị trí triển khai | Nhóm đặc trưng đầu vào | Mô hình chủ lực | Ngưỡng quyết định & Luồng xử lý | Hiệu năng & Độ trễ thực nghiệm |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tầng 1: Lọc sớm siêu nhanh** | Tiện ích trình duyệt (Browser Extension / WebAssembly) hoặc Edge Proxy | **Chỉ 55 đặc trưng URL** (0 độ trễ tải DOM/WHOIS) | **`Logistic Regression (L2 / L1 C=0,1)`** kết hợp luật **`Decision Tree (Pruned)`** & bộ phát hiện ngoại lai **`DBSCAN`** | - Nếu $P_{\text{LogReg}} \ge 0,85$ (hoặc URL `> 75` ký tự / thuộc cụm dị biệt DBSCAN): **Chặn/Cảnh báo ngay**.<br>- Nếu $P_{\text{LogReg}} \le 0,15$ và thuộc danh sách trắng (whitelist): **Cho qua tức thời**.<br>- Vùng nghi ngờ $0,15 < P < 0,85$ (đặc biệt URL ngắn `<= 50` ký tự): **Đẩy lên Tầng 2**. | `0,17 – 0,31 µs/URL`<br>(> `3 – 5` triệu URL/s)<br>URL dài `>75` ký tự đạt `F1 = 0,956 – 0,978`; dung lượng `< 1 KB` |
| **Tầng 2: Kiểm tra sâu & Triage vùng biên** | Máy chủ Tường lửa / Secure Web Gateway (SWG) doanh nghiệp | **Đầy đủ 81 đặc trưng** (URL + HTML/DOM + External có cache Redis) hoặc **PCA 90% (52D)** | **`SVM Kernel RBF (C=10, γ=scale)`** (dự phòng tăng tốc: `K-NN PCA 27D` xấp xỉ `decision_function` khi tải đột biến) | - Nếu $f_{\text{SVM}}(\mathbf{x}) > +1,0$: **Tự động chặn cứng**.<br>- Nếu $f_{\text{SVM}}(\mathbf{x}) < -1,0$: **Cho phép truy cập**.<br>- Nếu nằm trong **vùng biên mềm $|f_{\text{SVM}}(\mathbf{x})| \le 1,0$** (chỉ `16,8%` lưu lượng nhưng chứa `80,5% FP` & `65,1% FN`): **Mở cảnh báo xác nhận người dùng / phân tích Sandbox**. | `90,6 – 98,1 µs/URL`<br>(~`10.200 – 11.000` URL/s/lõi)<br>**`Recall = 96,24%`**<br>**`FPR = 3,59%`**<br>**`ROC-AUC = 0,9895`** |

### 5.3.2. Hướng nghiên cứu và cải tiến trong tương lai

1. **Tăng tốc xấp xỉ `SVM RBF` quy mô lớn và bộ nhớ đệm tín hiệu External**: Áp dụng kỹ thuật xấp xỉ hạt nhân như **Nyström Approximation** hoặc **Random Fourier Features** để đưa độ phức tạp suy luận của `SVM RBF` về $O(D)$ độc lập với kích thước tập huấn luyện; kết hợp hệ thống **Cache bất đồng bộ (Redis / DNS-WHOIS cache)** giúp cắt giảm trên 80% số truy vấn External lặp lại trên cùng tên miền gốc.
2. **Bổ sung mô hình Ensemble và Học sâu đa phương thức**: Thử nghiệm mở rộng sang các mô hình cây tăng cường (`XGBoost`, `LightGBM`) cho dữ liệu bảng, kết hợp mạng nơ-ron trên chuỗi ký tự URL (`1D-CNN` / `Char-Transformer`) và so sánh thị giác logo/giao diện đăng nhập (Visual Similarity) nhằm phát hiện các trang lừa đảo ẩn trên tên miền lâu năm bị chiếm quyền hoặc tên miền rút gọn.
3. **Vòng lặp học liên tục (Continuous Learning / MLOps)**: Tích hợp cơ chế thu thập phản hồi từ vùng biên mềm $|f_{\text{SVM}}(\mathbf{x})| \le 1$ và nguồn dữ liệu mối đe dọa trực tuyến (PhishTank, OpenPhish) để tái huấn luyện định kỳ, chống lại *concept drift* và duy trì tỷ lệ cảnh báo giả `FPR < 3%` trong môi trường doanh nghiệp thực tế.
