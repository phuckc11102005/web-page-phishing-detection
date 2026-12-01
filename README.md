# Hệ Thống Tự Động Nhận Diện Sớm Trang Web Lừa Đảo (Web Page Phishing Detection)

Repository phục vụ Bài tập lớn môn **Machine Learning**, nghiên cứu và xây dựng hệ thống nhận diện sớm các đường dẫn / trang web giả mạo ngân hàng, cổng đăng nhập đánh cắp tài khoản, định hướng tích hợp vào trình duyệt hoặc tường lửa doanh nghiệp.

- **Bộ dữ liệu**: [Web Page Phishing Detection Dataset (Kaggle)](https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset) (~11.430 bản ghi, 89 trường, nhãn nhị phân `status`: `legitimate` / `phishing`).
- **Tài liệu yêu cầu chi tiết**: Xem [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md).
- **Đề cương báo cáo tiểu luận (15–20 trang)**: Xem [`docs/REPORT_OUTLINE.md`](docs/REPORT_OUTLINE.md).
- **Hướng dẫn dữ liệu & kịch bản chạy**: Xem [`DATA_AND_EXPERIMENTS_GUIDE.txt`](DATA_AND_EXPERIMENTS_GUIDE.txt).

---

## Cấu Trúc Thư Mục Dự Án

```text
web-page-phishing-detection/
├── DATA_AND_EXPERIMENTS_GUIDE.txt   # File text hướng dẫn tải dữ liệu & chạy kịch bản (theo yêu cầu nộp bài)
├── configs/
│   └── experiment_config.yaml       # Cấu hình seed, tỷ lệ chia 4:1 / 7:3 / 6:4, danh mục mô hình
├── data/                            # Dữ liệu (được .gitignore để không đính kèm file nặng khi nộp)
│   ├── raw/                         # Đặt dataset_phishing.csv tải từ Kaggle tại đây
│   ├── interim/                     # Dữ liệu trung gian sau làm sạch
│   └── processed/                   # Đặc trưng đã chuẩn hóa / giảm chiều
├── docs/
│   ├── REQUIREMENTS.md              # Tổng hợp toàn bộ yêu cầu học phần & đề cương kỹ thuật
│   └── REPORT_OUTLINE.md            # Đề cương báo cáo A4 15-20 trang
├── notebooks/                       # Jupyter Notebooks phân tích khám phá & trực quan hóa từng bước
├── src/                             # Mã nguồn chính tái sử dụng
│   ├── config.py                    # Đọc cấu hình & quản lý đường dẫn
│   ├── data/preprocess.py           # Mục 2.1: Tiền xử lý & chuẩn hóa không rò rỉ
│   ├── features/                    # Mục 2.2: Giảm chiều dữ liệu (PCA, SVD, Factor Analysis, t-SNE)
│   ├── clustering/                  # Mục 2.3: Phân cụm không giám sát (K-Means, GMM, DBSCAN)
│   ├── classification/              # Mục 2.4(a,b): Phân loại 3 nhóm mô hình & Regularization
│   ├── regression_bridge/           # Mục 2.4(c): Chuyển đổi điểm hàm quyết định sang Hồi quy
│   ├── evaluation/                  # Các độ đo định lượng (Classification, Clustering, Regression)
│   └── visualization/               # Xuất biểu đồ chuẩn báo cáo (dpi=300)
├── scripts/
│   └── run_pipeline.py              # CLI chạy tái lập toàn bộ hoặc từng giai đoạn thực nghiệm
├── outputs/
│   ├── figures/                     # Hình ảnh biểu đồ tự động xuất phục vụ báo cáo & slide
│   ├── tables/                      # Bảng tổng hợp kết quả thực nghiệm (.csv / .md)
│   └── models/                      # Lưu trọng số mô hình tối ưu
├── report/                          # Bản mềm báo cáo tiểu luận
├── slides/                          # Bản trình chiếu thuyết trình
├── demo/                            # Prototype kiểm tra sớm URL độc hại (tùy chọn mở rộng)
└── tests/                           # Kiểm thử đơn vị (kiểm tra chống data leakage, kích thước chiều...)
```

---

## Danh Mục Mô Hình Đã Chốt & Phân Công Nhiệm Vụ (Nhóm Tối Đa 03 Thành Viên)

| Thành viên | Phụ trách chung | Mô hình / Phần thực nghiệm chuyên sâu |
| :--- | :--- | :--- |
| **Thành viên 1** | Khảo sát & Tiền xử lý dữ liệu (Mục 2.1), Pipeline chung | Giảm chiều `PCA` & `Factor Analysis` *(+ `t-SNE` 2D)* (Mục 2.2) + **Nhóm 1** (`Gaussian Naïve Bayes`, `Decision Tree`) |
| **Thành viên 2** | Trực quan hóa dữ liệu & Đánh giá tổng hợp | Phân cụm `K-Means` & `DBSCAN` (Mục 2.3) + **Nhóm 2** (`Logistic Regression`) |
| **Thành viên 3** | Thiết kế kịch bản đa tỷ lệ, chống Overfitting & Tổng hợp Báo cáo | **Nhóm 3** (`SVM Kernel RBF`) + **Mục 2.4(c)** Hồi quy điểm quyết định (`Ridge Regression` & `K-NN Regressor` trên gốc vs. `1/3` chiều) |

---

## Khởi Động Nhanh (Quickstart)

1. **Tải dữ liệu**: Tải `dataset_phishing.csv` từ [Kaggle](https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset) và đặt vào `data/raw/dataset_phishing.csv`.
2. **Cài đặt thư viện**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Kiểm tra pipeline**:
   ```powershell
   python scripts/run_pipeline.py --stage all
   ```
