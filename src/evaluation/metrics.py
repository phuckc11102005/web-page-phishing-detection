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
    homogeneity_score,
    completeness_score,
    v_measure_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def compute_cluster_purity(y_true, cluster_labels) -> float:
    """Tính độ thuần khiết cụm (Cluster Purity): (1/N) * sum_c max_j |C_c ∩ Y_j|."""
    y_arr = np.asarray(y_true)
    c_arr = np.asarray(cluster_labels)
    if len(y_arr) == 0:
        return 0.0
    total_correct = 0
    for c in np.unique(c_arr):
        mask = c_arr == c
        _, counts = np.unique(y_arr[mask], return_counts=True)
        total_correct += int(counts.max())
    return float(total_correct / len(y_arr))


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
    """Đánh giá định lượng kết quả phân cụm (nội tại + đối chiếu nhãn thực tế).

    Với các thuật toán có điểm nhiễu (nhãn `-1`, ví dụ DBSCAN):
    - `silhouette` và `davies_bouldin` được tính trên các cụm lõi (loại bỏ điểm nhiễu `-1`)
      nếu có >= 2 cụm lõi; đồng thời ghi nhận thêm `silhouette_all` và `davies_bouldin_all`
      trên toàn bộ tập điểm để đối chiếu đầy đủ.
    - Các độ đo đối chiếu nhãn thực tế (`ari`, `nmi`, `homogeneity`, `completeness`,
      `v_measure`, `purity`) được tính trên toàn bộ mẫu.
    """
    X_arr = np.asarray(X)
    labels = np.asarray(cluster_labels)
    n_total = len(labels)
    noise_mask = labels == -1
    n_noise = int(noise_mask.sum())
    non_noise_mask = ~noise_mask
    unique_core_clusters = set(labels[non_noise_mask].tolist())
    unique_all_labels = set(labels.tolist())

    metrics: dict[str, float] = {
        "n_clusters": float(len(unique_core_clusters)),
        "n_noise": float(n_noise),
        "noise_pct": float(n_noise / n_total * 100.0) if n_total > 0 else 0.0,
        "silhouette": float("nan"),
        "davies_bouldin": float("nan"),
        "silhouette_all": float("nan"),
        "davies_bouldin_all": float("nan"),
    }

    if len(unique_core_clusters) >= 2:
        X_eval = X_arr[non_noise_mask] if n_noise > 0 else X_arr
        l_eval = labels[non_noise_mask] if n_noise > 0 else labels
        metrics["silhouette"] = float(silhouette_score(X_eval, l_eval))
        metrics["davies_bouldin"] = float(davies_bouldin_score(X_eval, l_eval))

    if len(unique_all_labels) >= 2:
        if n_noise == 0 and not np.isnan(metrics["silhouette"]):
            metrics["silhouette_all"] = metrics["silhouette"]
            metrics["davies_bouldin_all"] = metrics["davies_bouldin"]
        else:
            metrics["silhouette_all"] = float(silhouette_score(X_arr, labels))
            metrics["davies_bouldin_all"] = float(davies_bouldin_score(X_arr, labels))

    if y_true is not None:
        y_arr = np.asarray(y_true)
        metrics["ari"] = float(adjusted_rand_score(y_arr, labels))
        metrics["nmi"] = float(normalized_mutual_info_score(y_arr, labels))
        metrics["homogeneity"] = float(homogeneity_score(y_arr, labels))
        metrics["completeness"] = float(completeness_score(y_arr, labels))
        metrics["v_measure"] = float(v_measure_score(y_arr, labels))
        metrics["purity"] = compute_cluster_purity(y_arr, labels)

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
