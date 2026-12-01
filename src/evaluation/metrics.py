"""Module tính toán các độ đo đánh giá cho Phân cụm, Phân loại và Hồi quy."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def evaluate_classification(y_true, y_pred, y_score=None) -> dict[str, float]:
    """Tính bộ độ đo chuẩn cho bài toán phân loại nhị phân."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return metrics


def evaluate_clustering(X, cluster_labels, y_true=None) -> dict[str, float]:
    """Đánh giá định lượng kết quả phân cụm (nội tại + đối chiếu nhãn thực tế)."""
    metrics: dict[str, float] = {}
    unique_clusters = set(cluster_labels) - {-1}
    if len(unique_clusters) >= 2:
        metrics["silhouette"] = float(silhouette_score(X, cluster_labels))
        metrics["davies_bouldin"] = float(davies_bouldin_score(X, cluster_labels))
    if y_true is not None:
        metrics["ari"] = float(adjusted_rand_score(y_true, cluster_labels))
        metrics["nmi"] = float(normalized_mutual_info_score(y_true, cluster_labels))
    return metrics


def evaluate_regression(y_true, y_pred) -> dict[str, float]:
    """Đánh giá mô hình hồi quy cho Mục 2.4(c)."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }
