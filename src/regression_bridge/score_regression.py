"""Module chuyển đổi sang bài toán Hồi quy từ hàm quyết định SVM RBF (Mục 2.4c)."""

from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor


def get_regressor_catalog(random_seed: int = 42) -> dict[str, object]:
    """Chốt 02 mô hình hồi quy (Phương án 3) xấp xỉ điểm hàm quyết định của SVM RBF:
    - Ridge Regression: Tuyến tính có hiệu chỉnh L2
    - K-NN Regressor: Phi tuyến dựa trên lân cận
    """
    del random_seed  # KNeighborsRegressor và Ridge (solver mặc định) mang tính tất định
    return {
        "ridge": Ridge(alpha=1.0),
        "knn_regressor": KNeighborsRegressor(n_neighbors=7, weights="distance"),
    }
