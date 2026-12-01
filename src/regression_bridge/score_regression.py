"""Module chuyển đổi sang bài toán Hồi quy từ hàm quyết định phân lớp (Mục 2.4c)."""

from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor


def get_regressor_catalog(random_seed: int = 42) -> dict[str, object]:
    """Khởi tạo >= 02 mô hình hồi quy phục vụ thực nghiệm xấp xỉ điểm hàm quyết định."""
    return {
        "ridge": Ridge(alpha=1.0),
        "knn_regressor": KNeighborsRegressor(n_neighbors=7, weights="distance"),
        "mlp_regressor": MLPRegressor(
            hidden_layer_sizes=(64, 32),
            alpha=1e-3,
            early_stopping=True,
            max_iter=300,
            random_state=random_seed,
        ),
    }
