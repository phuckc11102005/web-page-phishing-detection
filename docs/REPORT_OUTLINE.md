# Đề Cương Chi Tiết Báo Cáo Tiểu Luận (15 – 20 Trang A4)

> **Quy chuẩn trình bày**: Khổ A4, dài 15 – 20 trang, font **Times New Roman cỡ 13**, căn đều hai bên (Justified), giãn dòng **1.3 – 1.5**.

---

## Chương 1. Đặt Vấn Đề & Giới Thiệu Tổng Quan (2 – 3 trang)
1.1. Bối cảnh thực tiễn: Nguy cơ tấn công lừa đảo trực tuyến (Phishing) nhắm vào ngân hàng, cổng đăng nhập doanh nghiệp.  
1.2. Mục tiêu đề tài: Xây dựng hệ thống học máy nhận diện sớm URL/trang web độc hại để tích hợp vào trình duyệt hoặc tường lửa doanh nghiệp.  
1.3. Phát biểu bài toán dưới góc độ Học máy & Tổng quan quy trình thực hiện.  
1.4. Phân công nhiệm vụ các thành viên trong nhóm (tối đa 03 thành viên).

## Chương 2. Cơ Sở Lý Thuyết Các Phương Pháp Sử Dụng (3 – 4 trang)
2.1. Các phương pháp giảm chiều dữ liệu (PCA, Truncated SVD / Factor Analysis / t-SNE).  
2.2. Các phương pháp phân cụm không giám sát (K-Means, GMM – thuật toán EM, DBSCAN) và các độ đo đánh giá cụm.  
2.3. Các phương pháp phân loại có giám sát (đối chiếu Sinh vs. Phân biệt, Tuyến tính vs. Phi tuyến):
- Nhóm 1: Naïve Bayes, K-NN, Cây quyết định (Decision Tree).
- Nhóm 2: Hồi quy Logistic / Softmax, Mạng nơ-ron đa tầng (MLP).
- Nhóm 3: Máy học véc-tơ hỗ trợ (SVM – Linear & Kernel RBF).
2.4. Lý thuyết về Overfitting, các kỹ thuật Hiệu chỉnh (Regularization) và các phương pháp Hồi quy liên quan đến hàm điểm quyết định.

## Chương 3. Khảo Sát, Tiền Xử Lý, Giảm Chiều & Trực Quan Hóa Dữ Liệu (4 – 5 trang)
3.1. Mô tả cấu trúc bộ dữ liệu *Web Page Phishing Detection* (89 trường: nhóm đặc trưng URL, HTML/DOM, External) & thống kê sơ bộ.  
3.2. Quy trình làm sạch, xử lý ngoại lai/khuyết, mã hóa và chuẩn hóa dữ liệu; thống kê dữ liệu sau chuẩn hóa (Mục 2.1).  
3.3. Phân tích giảm chiều với $\ge 02$ phương pháp: phương sai giải thích (explained variance), trực quan hóa từng cặp trong 4 – 6 thành phần chính đầu tiên, mối liên hệ với nhãn `status` và so sánh các phương pháp giảm chiều (Mục 2.2).

## Chương 4. Thực Nghiệm, Đánh Giá & So Sánh Mô Hình (6 – 7 trang)
4.1. Thiết lập môi trường và các kịch bản thực nghiệm (`4:1`, `7:3`, `6:4`; dữ liệu gốc vs. giảm chiều; phân tích độ nhạy theo nhóm biến URL sớm).  
4.2. Thực nghiệm Phân cụm không giám sát (Mục 2.3): chọn số cụm, đánh giá định lượng (Silhouette, ARI, NMI) và trực quan hóa kép bằng màu sắc + hình dạng điểm.  
4.3. Thực nghiệm Phân loại chính (Mục 2.4a, 2.4b):
- So sánh hiệu năng các mô hình thuộc 3 nhóm trên dữ liệu gốc và dữ liệu giảm chiều qua 3 tỷ lệ chia mẫu.
- Phân tích hiện tượng Overfitting và hiệu quả của Regularization.
- Đánh giá tương quan dự đoán – thực tế (Confusion Matrix, ROC-AUC, phân tích lỗi FP/FN) và tính phù hợp thực tiễn.
4.4. Thực nghiệm chuyển đổi sang bài toán Hồi quy trên giá trị hàm quyết định (Mục 2.4c):
- So sánh ít nhất 02 mô hình hồi quy trên dữ liệu nguyên bản vs. dữ liệu nén còn `1/3` số chiều; giải thích bản chất kết quả.

## Chương 5. Kết Luận & Hướng Phát Triển (1 – 1.5 trang)
5.1. Tổng kết các kết quả đạt được và mô hình tối ưu nhất cho bài toán chặn sớm Phishing.  
5.2. Hạn chế hiện tại (phụ thuộc truy vấn bên ngoài như WHOIS/PageRank gây trễ) và hướng cải tiến (chạy phân tầng: lọc nhanh bằng URL-features trên trình duyệt, kiểm tra sâu trên tường lửa).  

## Tài Liệu Tham Khảo & Phụ Lục
