"""Module phân cụm không giám sát (Mục 2.3): K-Means và DBSCAN (phát hiện URL ngoại lai).

Quy chuẩn cốt lõi:
- Loại bỏ hoàn toàn cột nhãn đầu ra `status` và cột định danh `url` trước khi chuẩn hóa,
  giảm chiều PCA và chạy phân cụm (100% không giám sát).
- So sánh phân cụm trên không gian gốc đã chuẩn hóa (StandardScaler) với các không gian
  giảm chiều PCA tái sử dụng từ `src/features/dimensionality_reduction.py`.
- Nhãn thực tế `status` chỉ được dùng SAU khi phân cụm xong để đánh giá đối chiếu
  (ARI, NMI, Homogeneity, Completeness, V-Measure, Purity), phân tích phân bố lớp trong
  từng cụm và trực quan hóa đồng thời màu sắc (cụm) + hình dạng điểm (nhãn thật).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

from src.data.preprocess import (
    build_scaler,
    get_feature_group,
    prepare_preprocessed_data,
)
from src.evaluation.metrics import evaluate_clustering
from src.features.dimensionality_reduction import (
    build_reducer,
    compute_one_third_dim,
)


@dataclass
class UnsupervisedSpaces:
    """Các không gian đặc trưng không nhãn phục vụ so sánh phân cụm (Mục 2.3)."""

    X_raw: pd.DataFrame
    X_scaled: pd.DataFrame
    feature_names: list[str]
    Z_pca_compact: pd.DataFrame
    Z_pca_one_third: pd.DataFrame
    Z_pca_90: pd.DataFrame
    pca_compact_evr: np.ndarray
    pca_one_third_evr_sum: float
    pca_90_evr_sum: float
    pca_compact_dim: int
    pca_one_third_dim: int
    pca_90_dim: int


@dataclass
class ClusteringArtifacts:
    """Tổng hợp toàn bộ kết quả thực nghiệm Mục 2.3 (K-Means & DBSCAN)."""

    n_samples: int
    n_features_scaled: int
    pca_compact_dim: int
    pca_one_third_dim: int
    pca_90_dim: int
    kmeans_selected_k: int
    dbscan_selected_eps: float
    dbscan_selected_min_samples: int
    spaces: UnsupervisedSpaces
    y_true: pd.Series
    urls: pd.Series
    kmeans_sweep_df: pd.DataFrame
    dbscan_sweep_df: pd.DataFrame
    comparison_df: pd.DataFrame
    cluster_distribution_df: pd.DataFrame
    dbscan_noise_profile_df: pd.DataFrame
    dbscan_noise_samples_df: pd.DataFrame
    kmeans_full_labels: np.ndarray
    kmeans_pca_labels: np.ndarray
    kmeans_pca_k2_labels: np.ndarray
    kmeans_pca_k5_labels: np.ndarray
    dbscan_pca_labels: np.ndarray
    dbscan_full_labels: np.ndarray
    kdist_pca_curves: dict[int, np.ndarray]
    kdist_full_curves: dict[int, np.ndarray]
    vis_indices: np.ndarray
    vis_pca_2d: pd.DataFrame
    vis_tsne_2d: pd.DataFrame


def build_clustering_model(
    method: str,
    n_clusters: int = 2,
    random_seed: int = 42,
    **kwargs: Any,
) -> KMeans | DBSCAN:
    """Khởi tạo thuật toán phân cụm sau khi đã loại bỏ nhãn đầu ra `status`."""
    method_key = method.lower()
    if method_key == "kmeans":
        n_init = kwargs.pop("n_init", 10)
        return KMeans(
            n_clusters=n_clusters,
            random_state=random_seed,
            n_init=n_init,
            **kwargs,
        )
    if method_key == "dbscan":
        return DBSCAN(**kwargs)
    raise ValueError(f"Thuật toán phân cụm không hợp lệ: {method}")


def _canonicalize_cluster_labels(labels: np.ndarray) -> np.ndarray:
    """Sắp xếp lại chỉ số cụm (trừ nhiễu -1) theo kích thước giảm dần (hoàn toàn không dùng nhãn thật)."""
    arr = np.asarray(labels, dtype=int)
    core_ids = [int(c) for c in np.unique(arr) if c != -1]
    if not core_ids:
        return arr.copy()

    # Sắp xếp giảm dần theo số lượng mẫu (tie-break theo chỉ số cũ)
    counts = {c: int((arr == c).sum()) for c in core_ids}
    ordered = sorted(core_ids, key=lambda c: (-counts[c], c))
    mapping = {old_id: new_id for new_id, old_id in enumerate(ordered)}

    relabeled = arr.copy()
    for old_id, new_id in mapping.items():
        relabeled[arr == old_id] = new_id
    return relabeled


def prepare_unsupervised_spaces(
    X: pd.DataFrame,
    cfg: dict[str, Any],
) -> UnsupervisedSpaces:
    """Chuẩn hóa dữ liệu không nhãn và tạo các không gian giảm chiều PCA phục vụ phân cụm.

    Tuyệt đối không nhận hay sử dụng cột nhãn `status` hay cột định danh `url`.
    """
    id_col = cfg["dataset"]["id_column"]
    target_col = cfg["dataset"]["target_column"]
    for forbidden in (id_col, target_col):
        if forbidden in X.columns:
            raise ValueError(
                f"Phát hiện cột '{forbidden}' trong ma trận đầu vào phân cụm! "
                "Phải loại bỏ hoàn toàn cột định danh và cột nhãn trước khi phân cụm."
            )

    random_seed = int(cfg["project"]["random_seed"])
    scaler_name = str(cfg["preprocessing"]["scaler"])
    cluster_cfg = cfg.get("clustering", {})
    dim_cfg = cfg.get("dimensionality_reduction", {})

    n_features = X.shape[1]
    pca_compact_dim = min(int(cluster_cfg.get("pca_n_components", 6)), n_features)
    pca_one_third_dim = compute_one_third_dim(n_features)
    variance_threshold = float(dim_cfg.get("variance_threshold", 0.90))

    scaler = build_scaler(scaler_name)
    X_scaled_arr = scaler.fit_transform(X.values)
    X_scaled = pd.DataFrame(X_scaled_arr, columns=X.columns, index=X.index)

    # PCA không giám sát trên không gian đã chuẩn hóa
    pca_compact = build_reducer("pca", n_components=pca_compact_dim, random_seed=random_seed)
    Z_compact_arr = pca_compact.fit_transform(X_scaled_arr)
    Z_pca_compact = pd.DataFrame(
        Z_compact_arr,
        columns=[f"PC{i}" for i in range(1, Z_compact_arr.shape[1] + 1)],
        index=X.index,
    )

    pca_one_third = build_reducer("pca", n_components=pca_one_third_dim, random_seed=random_seed)
    Z_1_3_arr = pca_one_third.fit_transform(X_scaled_arr)
    Z_pca_one_third = pd.DataFrame(
        Z_1_3_arr,
        columns=[f"PC{i}" for i in range(1, Z_1_3_arr.shape[1] + 1)],
        index=X.index,
    )

    pca_90 = build_reducer("pca", n_components=variance_threshold, random_seed=random_seed)
    Z_90_arr = pca_90.fit_transform(X_scaled_arr)
    Z_pca_90 = pd.DataFrame(
        Z_90_arr,
        columns=[f"PC{i}" for i in range(1, Z_90_arr.shape[1] + 1)],
        index=X.index,
    )

    return UnsupervisedSpaces(
        X_raw=X.copy(),
        X_scaled=X_scaled,
        feature_names=list(X.columns),
        Z_pca_compact=Z_pca_compact,
        Z_pca_one_third=Z_pca_one_third,
        Z_pca_90=Z_pca_90,
        pca_compact_evr=pca_compact.explained_variance_ratio_.copy(),
        pca_one_third_evr_sum=float(np.sum(pca_one_third.explained_variance_ratio_)),
        pca_90_evr_sum=float(np.sum(pca_90.explained_variance_ratio_)),
        pca_compact_dim=int(Z_compact_arr.shape[1]),
        pca_one_third_dim=int(Z_1_3_arr.shape[1]),
        pca_90_dim=int(Z_90_arr.shape[1]),
    )


def compute_k_distance_curves(
    Z: np.ndarray,
    k_values: list[int],
) -> dict[int, np.ndarray]:
    """Tính đường cong khoảng cách láng giềng thứ k (k-distance) tăng dần để chọn `eps` cho DBSCAN."""
    max_k = max(k_values)
    nn = NearestNeighbors(n_neighbors=max_k, metric="euclidean")
    nn.fit(Z)
    distances, _ = nn.kneighbors(Z)

    curves: dict[int, np.ndarray] = {}
    for k in sorted(k_values):
        curves[int(k)] = np.sort(distances[:, k - 1])
    return curves


def run_kmeans_sweep(
    spaces: UnsupervisedSpaces,
    y_true: pd.Series,
    k_candidates: list[int],
    selected_k: int = 3,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, dict[tuple[str, int], np.ndarray]]:
    """Khảo sát K-Means theo `k` trên không gian gốc đã chuẩn hóa và các không gian PCA."""
    y_arr = y_true.values
    space_map: list[tuple[str, str, np.ndarray]] = [
        ("Full_Scaled", f"Gốc đã chuẩn hóa ({spaces.X_scaled.shape[1]}D)", spaces.X_scaled.values),
        (
            "PCA_90pct",
            f"PCA >=90% phương sai ({spaces.pca_90_dim}D)",
            spaces.Z_pca_90.values,
        ),
        (
            "PCA_1_3_Dim",
            f"PCA 1/3 số chiều ({spaces.pca_one_third_dim}D)",
            spaces.Z_pca_one_third.values,
        ),
        (
            "PCA_Compact",
            f"PCA {spaces.pca_compact_dim} thành phần đầu ({spaces.pca_compact_dim}D)",
            spaces.Z_pca_compact.values,
        ),
    ]

    rows: list[dict[str, Any]] = []
    saved_labels: dict[tuple[str, int], np.ndarray] = {}
    k_sorted = sorted(int(k) for k in k_candidates)

    for space_key, space_label, Z in space_map:
        prev_inertia: float | None = None
        base_inertia: float | None = None

        for k in k_sorted:
            km = build_clustering_model("kmeans", n_clusters=k, random_seed=random_seed, n_init=10)
            t0 = time.perf_counter()
            raw_labels = km.fit_predict(Z)
            fit_time = time.perf_counter() - t0
            labels = _canonicalize_cluster_labels(raw_labels)

            inertia = float(km.inertia_)
            if base_inertia is None:
                base_inertia = inertia
            inertia_norm = inertia / base_inertia if base_inertia > 0 else 1.0
            inertia_drop_pct = (
                (prev_inertia - inertia) / prev_inertia * 100.0
                if (prev_inertia is not None and prev_inertia > 0)
                else np.nan
            )
            prev_inertia = inertia

            metrics = evaluate_clustering(Z, labels, y_true=y_arr)
            sizes = [int((labels == c).sum()) for c in range(k)]

            rows.append(
                {
                    "space_key": space_key,
                    "feature_space": space_label,
                    "n_dims": int(Z.shape[1]),
                    "k": k,
                    "inertia": round(inertia, 2),
                    "inertia_norm": round(inertia_norm, 4),
                    "inertia_drop_pct": round(inertia_drop_pct, 2) if pd.notna(inertia_drop_pct) else np.nan,
                    "silhouette": round(metrics["silhouette"], 4),
                    "davies_bouldin": round(metrics["davies_bouldin"], 4),
                    "ari": round(metrics["ari"], 4),
                    "nmi": round(metrics["nmi"], 4),
                    "homogeneity": round(metrics["homogeneity"], 4),
                    "completeness": round(metrics["completeness"], 4),
                    "v_measure": round(metrics["v_measure"], 4),
                    "purity": round(metrics["purity"], 4),
                    "min_cluster_size": min(sizes),
                    "max_cluster_size": max(sizes),
                    "cluster_sizes": str(sizes),
                    "fit_time_sec": round(fit_time, 3),
                }
            )

            if k in (2, selected_k, 5):
                saved_labels[(space_key, k)] = labels

    return pd.DataFrame(rows), saved_labels


def run_dbscan_sweep(
    spaces: UnsupervisedSpaces,
    y_true: pd.Series,
    eps_candidates: list[float],
    selected_eps: float = 2.0,
    selected_min_samples: int = 20,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Khảo sát DBSCAN trên không gian PCA gọn và đối chứng với không gian gốc 81D (lời nguyền số chiều)."""
    y_arr = y_true.values
    Z_pca = spaces.Z_pca_compact.values
    Z_full = spaces.X_scaled.values
    pca_label = f"PCA {spaces.pca_compact_dim}D"
    full_label = f"Gốc đã chuẩn hóa ({spaces.X_scaled.shape[1]}D)"

    configs: list[tuple[str, str, np.ndarray, float, int, str]] = []
    # Khảo sát các giá trị eps trên PCA với min_samples đã chọn
    for eps in sorted(set(float(e) for e in eps_candidates) | {float(selected_eps)}):
        note = "Cấu hình tối ưu chọn theo khuỷu tay k-distance" if abs(eps - selected_eps) < 1e-9 else "Khảo sát độ nhạy eps trên PCA"
        configs.append(("PCA_Compact", pca_label, Z_pca, eps, selected_min_samples, note))

    # Thêm đối chứng min_samples=15 và cấu hình tham chiếu min_samples=10 trên PCA
    configs.append(("PCA_Compact", pca_label, Z_pca, selected_eps, 15, "Đối chứng min_samples=15 trên PCA"))
    configs.append(("PCA_Compact", pca_label, Z_pca, 2.5, 10, "Đối chứng tham số khởi đầu (eps=2.5, ms=10) trên PCA"))

    # Đối chứng trực tiếp trên không gian gốc 81D để minh chứng lời nguyền số chiều
    configs.append(("Full_Scaled", full_label, Z_full, 2.5, 10, "Đối chứng trên 81D (lời nguyền số chiều: đa số thành nhiễu)"))
    configs.append(("Full_Scaled", full_label, Z_full, 7.0, selected_min_samples, "Đối chứng trên 81D sau nới eps theo k-distance 81D"))

    rows: list[dict[str, Any]] = []
    selected_pca_labels: np.ndarray | None = None
    contrast_full_labels: np.ndarray | None = None

    for space_key, space_label, Z, eps, ms, note in configs:
        model = build_clustering_model("dbscan", eps=eps, min_samples=ms)
        t0 = time.perf_counter()
        raw_labels = model.fit_predict(Z)
        fit_time = time.perf_counter() - t0
        labels = _canonicalize_cluster_labels(raw_labels)

        metrics = evaluate_clustering(Z, labels, y_true=y_arr)
        noise_mask = labels == -1
        n_noise = int(noise_mask.sum())
        noise_phish_pct = float(y_arr[noise_mask].mean() * 100.0) if n_noise > 0 else np.nan

        rows.append(
            {
                "space_key": space_key,
                "feature_space": space_label,
                "n_dims": int(Z.shape[1]),
                "eps": float(eps),
                "min_samples": int(ms),
                "n_clusters": int(metrics["n_clusters"]),
                "n_noise": n_noise,
                "noise_pct": round(metrics["noise_pct"], 2),
                "noise_phishing_pct": round(noise_phish_pct, 2) if pd.notna(noise_phish_pct) else np.nan,
                "silhouette": round(metrics["silhouette"], 4) if pd.notna(metrics["silhouette"]) else np.nan,
                "silhouette_all": round(metrics["silhouette_all"], 4) if pd.notna(metrics["silhouette_all"]) else np.nan,
                "davies_bouldin": round(metrics["davies_bouldin"], 4) if pd.notna(metrics["davies_bouldin"]) else np.nan,
                "ari": round(metrics["ari"], 4),
                "nmi": round(metrics["nmi"], 4),
                "homogeneity": round(metrics["homogeneity"], 4),
                "completeness": round(metrics["completeness"], 4),
                "v_measure": round(metrics["v_measure"], 4),
                "purity": round(metrics["purity"], 4),
                "fit_time_sec": round(fit_time, 3),
                "note": note,
            }
        )

        if space_key == "PCA_Compact" and abs(eps - selected_eps) < 1e-9 and ms == selected_min_samples:
            selected_pca_labels = labels
        if space_key == "Full_Scaled" and abs(eps - 2.5) < 1e-9 and ms == 10:
            contrast_full_labels = labels

    assert selected_pca_labels is not None
    assert contrast_full_labels is not None
    return pd.DataFrame(rows), selected_pca_labels, contrast_full_labels


def compute_cluster_label_distribution(
    cluster_labels: np.ndarray,
    y_true: pd.Series,
    model_name: str,
    feature_space: str,
) -> pd.DataFrame:
    """Lập bảng phân bố tỷ lệ `legitimate` vs. `phishing` trong từng cụm (bao gồm cụm nhiễu -1)."""
    labels = np.asarray(cluster_labels, dtype=int)
    y_arr = y_true.values
    n_total = len(labels)

    unique_ids = sorted(set(labels.tolist()), key=lambda c: (c == -1, c))
    records: list[dict[str, Any]] = []
    for cid in unique_ids:
        mask = labels == cid
        n_c = int(mask.sum())
        n_legit = int((y_arr[mask] == 0).sum())
        n_phish = int((y_arr[mask] == 1).sum())
        legit_pct = n_legit / n_c * 100.0 if n_c > 0 else 0.0
        phish_pct = n_phish / n_c * 100.0 if n_c > 0 else 0.0
        dominant = "phishing" if n_phish >= n_legit else "legitimate"
        purity_c = max(n_legit, n_phish) / n_c * 100.0 if n_c > 0 else 0.0

        records.append(
            {
                "model": model_name,
                "feature_space": feature_space,
                "cluster_id": int(cid),
                "cluster_label": "Noise / Ngoại lai (-1)" if cid == -1 else f"Cụm {cid}",
                "n_samples": n_c,
                "pct_of_total": round(n_c / n_total * 100.0, 2) if n_total > 0 else 0.0,
                "n_legitimate": n_legit,
                "legitimate_pct": round(legit_pct, 2),
                "n_phishing": n_phish,
                "phishing_pct": round(phish_pct, 2),
                "dominant_class": dominant,
                "cluster_purity_pct": round(purity_c, 2),
            }
        )
    return pd.DataFrame(records)


def analyze_dbscan_noise(
    X_raw: pd.DataFrame,
    X_scaled: pd.DataFrame,
    Z_pca_compact: pd.DataFrame,
    urls: pd.Series,
    y_true: pd.Series,
    dbscan_labels: np.ndarray,
    top_n_features: int = 15,
    top_n_urls: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Phân tích đặc trưng và trích xuất ví dụ các URL ngoại lai/nhiễu (cluster == -1) của DBSCAN."""
    noise_mask = np.asarray(dbscan_labels) == -1
    core_mask = ~noise_mask

    feature_rows: list[dict[str, Any]] = []
    if noise_mask.any() and core_mask.any():
        for col in X_scaled.columns:
            z_noise = float(X_scaled.loc[noise_mask, col].mean())
            z_core = float(X_scaled.loc[core_mask, col].mean())
            z_shift = z_noise - z_core
            feature_rows.append(
                {
                    "feature": col,
                    "group": get_feature_group(col),
                    "noise_z_mean": round(z_noise, 4),
                    "core_z_mean": round(z_core, 4),
                    "z_shift_noise_minus_core": round(z_shift, 4),
                    "abs_z_shift": round(abs(z_shift), 4),
                    "noise_raw_mean": round(float(X_raw.loc[noise_mask, col].mean()), 3),
                    "core_raw_mean": round(float(X_raw.loc[core_mask, col].mean()), 3),
                    "noise_raw_median": round(float(X_raw.loc[noise_mask, col].median()), 3),
                    "core_raw_median": round(float(X_raw.loc[core_mask, col].median()), 3),
                }
            )
    noise_profile_df = (
        pd.DataFrame(feature_rows)
        .sort_values("abs_z_shift", ascending=False)
        .head(top_n_features)
        .reset_index(drop=True)
    )

    # Trích xuất Top URL ngoại lai tiêu biểu (xa tâm phân bố PCA nhất)
    sample_rows: list[dict[str, Any]] = []
    if noise_mask.any():
        pca_norm = np.linalg.norm(Z_pca_compact.values, axis=1)
        noise_idx = np.where(noise_mask)[0]
        ranked_idx = noise_idx[np.argsort(pca_norm[noise_idx])[::-1][:top_n_urls]]
        for idx in ranked_idx:
            raw_url = str(urls.iloc[idx])
            short_url = raw_url if len(raw_url) <= 68 else raw_url[:65] + "..."
            sample_rows.append(
                {
                    "url_preview": short_url,
                    "true_status": "phishing" if int(y_true.iloc[idx]) == 1 else "legitimate",
                    "pca_radius": round(float(pca_norm[idx]), 2),
                    "length_url": int(X_raw["length_url"].iloc[idx]) if "length_url" in X_raw.columns else np.nan,
                    "nb_dots": int(X_raw["nb_dots"].iloc[idx]) if "nb_dots" in X_raw.columns else np.nan,
                    "nb_eq": int(X_raw["nb_eq"].iloc[idx]) if "nb_eq" in X_raw.columns else np.nan,
                    "nb_hyperlinks": int(X_raw["nb_hyperlinks"].iloc[idx]) if "nb_hyperlinks" in X_raw.columns else np.nan,
                    "page_rank": int(X_raw["page_rank"].iloc[idx]) if "page_rank" in X_raw.columns else np.nan,
                }
            )
    noise_samples_df = pd.DataFrame(sample_rows)
    return noise_profile_df, noise_samples_df


def build_comparison_table(
    kmeans_sweep_df: pd.DataFrame,
    dbscan_sweep_df: pd.DataFrame,
    selected_k: int,
    selected_eps: float,
    selected_min_samples: int,
) -> pd.DataFrame:
    """Tạo bảng đối chiếu tổng hợp giữa các cấu hình K-Means và DBSCAN trên không gian gốc vs. PCA."""
    rows: list[dict[str, Any]] = []

    km_selections = [
        ("Full_Scaled", 2, "K-Means (k=2, tối đa Silhouette)"),
        ("Full_Scaled", selected_k, f"K-Means (k={selected_k}, chọn theo Elbow & cấu trúc)"),
        ("PCA_90pct", selected_k, f"K-Means (k={selected_k}, PCA >=90% phương sai)"),
        ("PCA_1_3_Dim", selected_k, f"K-Means (k={selected_k}, PCA 1/3 số chiều)"),
        ("PCA_Compact", 2, "K-Means (k=2, PCA gọn)"),
        ("PCA_Compact", selected_k, f"K-Means (k={selected_k}, PCA gọn – chính)"),
        ("PCA_Compact", 5, "K-Means (k=5, PCA gọn – phân rã mịn)"),
    ]
    for skey, k_val, label in km_selections:
        sub = kmeans_sweep_df[(kmeans_sweep_df["space_key"] == skey) & (kmeans_sweep_df["k"] == k_val)]
        if sub.empty:
            continue
        r = sub.iloc[0]
        rows.append(
            {
                "algorithm": label,
                "feature_space": r["feature_space"],
                "n_dims": int(r["n_dims"]),
                "n_clusters": int(r["k"]),
                "n_noise": 0,
                "noise_pct": 0.0,
                "silhouette": r["silhouette"],
                "davies_bouldin": r["davies_bouldin"],
                "ari": r["ari"],
                "nmi": r["nmi"],
                "homogeneity": r["homogeneity"],
                "purity": r["purity"],
                "fit_time_sec": r["fit_time_sec"],
            }
        )

    db_selections = [
        ("Full_Scaled", 2.5, 10, "DBSCAN (eps=2.5, ms=10 – đối chứng 81D)"),
        ("Full_Scaled", 7.0, selected_min_samples, f"DBSCAN (eps=7.0, ms={selected_min_samples} – 81D nới eps)"),
        ("PCA_Compact", selected_eps, selected_min_samples, f"DBSCAN (eps={selected_eps}, ms={selected_min_samples} – PCA chính)"),
    ]
    for skey, eps_v, ms_v, label in db_selections:
        sub = dbscan_sweep_df[
            (dbscan_sweep_df["space_key"] == skey)
            & (np.isclose(dbscan_sweep_df["eps"], eps_v))
            & (dbscan_sweep_df["min_samples"] == ms_v)
        ]
        if sub.empty:
            continue
        r = sub.iloc[0]
        rows.append(
            {
                "algorithm": label,
                "feature_space": r["feature_space"],
                "n_dims": int(r["n_dims"]),
                "n_clusters": int(r["n_clusters"]),
                "n_noise": int(r["n_noise"]),
                "noise_pct": r["noise_pct"],
                "silhouette": r["silhouette"],
                "davies_bouldin": r["davies_bouldin"],
                "ari": r["ari"],
                "nmi": r["nmi"],
                "homogeneity": r["homogeneity"],
                "purity": r["purity"],
                "fit_time_sec": r["fit_time_sec"],
            }
        )

    return pd.DataFrame(rows)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Chuyển DataFrame sang bảng Markdown sạch mà không phụ thuộc gói `tabulate`."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(val).replace("\n", " ") for val in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def export_clustering_tables(
    artifacts: ClusteringArtifacts,
    tables_dir: Path,
) -> list[Path]:
    """Xuất toàn bộ bảng định lượng Mục 2.3 ra CSV và Markdown vào `outputs/tables/`."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    files: dict[str, pd.DataFrame] = {
        "table_2_3_kmeans_sweep.csv": artifacts.kmeans_sweep_df,
        "table_2_3_dbscan_sweep.csv": artifacts.dbscan_sweep_df,
        "table_2_3_clustering_comparison.csv": artifacts.comparison_df,
        "table_2_3_cluster_label_distribution.csv": artifacts.cluster_distribution_df,
        "table_2_3_dbscan_noise_analysis.csv": artifacts.dbscan_noise_profile_df,
        "table_2_3_dbscan_noise_samples.csv": artifacts.dbscan_noise_samples_df,
    }
    for filename, df_out in files.items():
        path = tables_dir / filename
        df_out.to_csv(path, index=False, encoding="utf-8-sig")
        saved.append(path)

    noise_mask = artifacts.dbscan_pca_labels == -1
    n_noise = int(noise_mask.sum())
    noise_pct = n_noise / artifacts.n_samples * 100.0
    noise_phish_pct = float(artifacts.y_true.values[noise_mask].mean() * 100.0) if n_noise > 0 else 0.0

    md_path = tables_dir / "table_2_3_clustering_summary.md"
    md_content = (
        "# Tổng Hợp Kết Quả Phân Cụm Không Giám Sát (Mục 2.3)\n\n"
        f"- Tổng số mẫu phân cụm (đã loại hoàn toàn `url` và `status`): **{artifacts.n_samples:,}** trang web.\n"
        f"- Không gian gốc đã chuẩn hóa (`StandardScaler`): **{artifacts.n_features_scaled}** đặc trưng.\n"
        f"- Không gian giảm chiều PCA đối chiếu: **{artifacts.pca_90_dim}D** ($\\ge 90\\%$ phương sai), "
        f"**{artifacts.pca_one_third_dim}D** (1/3 số chiều), và **{artifacts.pca_compact_dim}D** "
        f"({np.sum(artifacts.spaces.pca_compact_evr) * 100:.2f}% phương sai – tối ưu tránh lời nguyền số chiều).\n"
        f"- Cấu hình `K-Means` chọn phân tích chính: **$k = {artifacts.kmeans_selected_k}$** "
        "(so sánh thêm $k = 2$ tối đa Silhouette và $k = 5$ phân rã mịn).\n"
        f"- Cấu hình `DBSCAN` chọn theo biểu đồ k-distance trên PCA {artifacts.pca_compact_dim}D: "
        f"**`eps = {artifacts.dbscan_selected_eps}`, `min_samples = {artifacts.dbscan_selected_min_samples}`** "
        f"(phát hiện **{n_noise:,}** URL ngoại lai = **{noise_pct:.2f}%**, trong đó **{noise_phish_pct:.2f}%** là `phishing`).\n\n"
        "## 1. Bảng So Sánh Tổng Hợp K-Means & DBSCAN (Gốc Chuẩn Hóa vs. PCA)\n\n"
        f"{_df_to_markdown(artifacts.comparison_df)}\n"
        "## 2. Khảo Sát K-Means Theo k ∈ [2, 3, 4, 5, 6]\n\n"
        f"{_df_to_markdown(artifacts.kmeans_sweep_df.drop(columns=['space_key', 'cluster_sizes']))}\n"
        "## 3. Khảo Sát Siêu Tham Số DBSCAN (PCA vs. Gốc 81D)\n\n"
        f"{_df_to_markdown(artifacts.dbscan_sweep_df.drop(columns=['space_key']))}\n"
        "## 4. Phân Bố Tỷ Lệ Legitimate vs. Phishing Trong Từng Cụm\n\n"
        f"{_df_to_markdown(artifacts.cluster_distribution_df)}\n"
        "## 5. Hồ Sơ Đặc Trưng Nhóm URL Ngoại Lai / Nhiễu DBSCAN (Cluster -1 vs. Cụm Lõi)\n\n"
        f"{_df_to_markdown(artifacts.dbscan_noise_profile_df)}\n"
    )
    md_path.write_text(md_content, encoding="utf-8")
    saved.append(md_path)
    return saved


def run_clustering_stage(
    cfg: dict[str, Any],
    repo_root: Path,
    save_outputs: bool = True,
) -> ClusteringArtifacts:
    """Chạy trọn vẹn Giai đoạn 2.3 (Phân cụm không giám sát: K-Means & DBSCAN)."""
    from src.visualization.plots import (
        plot_cluster_composition_and_noise,
        plot_clustering_2d_color_shape,
        plot_dbscan_kdistance,
        plot_kmeans_elbow_silhouette,
    )

    random_seed = int(cfg["project"]["random_seed"])
    cluster_cfg = cfg.get("clustering", {})
    k_candidates = [int(k) for k in cluster_cfg.get("k_candidates", [2, 3, 4, 5, 6])]
    selected_k = int(cluster_cfg.get("kmeans_selected_k", 3))

    dbscan_cfg = cluster_cfg.get("dbscan", {})
    selected_eps = float(dbscan_cfg.get("eps", 2.0))
    selected_min_samples = int(dbscan_cfg.get("min_samples", 20))
    eps_candidates = [float(e) for e in dbscan_cfg.get("eps_candidates", [1.2, 1.5, 1.8, 2.0, 2.5])]
    kdist_neighbors = [int(m) for m in dbscan_cfg.get("kdist_neighbors", [10, 15, 20])]

    # 1. Tái sử dụng tiền xử lý từ Mục 2.1; tách sạch X không chứa `url` và `status`
    prep = prepare_preprocessed_data(cfg, repo_root)
    spaces = prepare_unsupervised_spaces(prep.X, cfg)

    # 2. Khảo sát K-Means theo k in [2..6] trên không gian gốc vs. PCA
    kmeans_sweep_df, km_labels_map = run_kmeans_sweep(
        spaces=spaces,
        y_true=prep.y,
        k_candidates=k_candidates,
        selected_k=selected_k,
        random_seed=random_seed,
    )
    kmeans_full_labels = km_labels_map[("Full_Scaled", selected_k)]
    kmeans_pca_labels = km_labels_map[("PCA_Compact", selected_k)]
    kmeans_pca_k2_labels = km_labels_map[("PCA_Compact", 2)]
    kmeans_pca_k5_labels = km_labels_map.get(("PCA_Compact", 5), kmeans_pca_labels)

    # 3. Tính đường cong k-distance (PCA gọn & gốc 81D) và khảo sát DBSCAN
    kdist_pca_curves = compute_k_distance_curves(spaces.Z_pca_compact.values, kdist_neighbors)
    kdist_full_curves = compute_k_distance_curves(
        spaces.X_scaled.values,
        sorted({min(kdist_neighbors), selected_min_samples}),
    )
    dbscan_sweep_df, dbscan_pca_labels, dbscan_full_labels = run_dbscan_sweep(
        spaces=spaces,
        y_true=prep.y,
        eps_candidates=eps_candidates,
        selected_eps=selected_eps,
        selected_min_samples=selected_min_samples,
    )

    # 4. Bảng so sánh tổng hợp & bảng phân bố tỷ lệ legitimate vs. phishing trong từng cụm
    comparison_df = build_comparison_table(
        kmeans_sweep_df=kmeans_sweep_df,
        dbscan_sweep_df=dbscan_sweep_df,
        selected_k=selected_k,
        selected_eps=selected_eps,
        selected_min_samples=selected_min_samples,
    )

    dist_frames = [
        compute_cluster_label_distribution(
            km_labels_map[("Full_Scaled", 2)],
            prep.y,
            "K-Means (k=2)",
            f"Full Scaled ({spaces.X_scaled.shape[1]}D)",
        ),
        compute_cluster_label_distribution(
            kmeans_full_labels,
            prep.y,
            f"K-Means (k={selected_k})",
            f"Full Scaled ({spaces.X_scaled.shape[1]}D)",
        ),
        compute_cluster_label_distribution(
            kmeans_pca_labels,
            prep.y,
            f"K-Means (k={selected_k})",
            f"PCA {spaces.pca_compact_dim}D",
        ),
        compute_cluster_label_distribution(
            kmeans_pca_k5_labels,
            prep.y,
            "K-Means (k=5)",
            f"PCA {spaces.pca_compact_dim}D",
        ),
        compute_cluster_label_distribution(
            dbscan_pca_labels,
            prep.y,
            f"DBSCAN (eps={selected_eps}, ms={selected_min_samples})",
            f"PCA {spaces.pca_compact_dim}D",
        ),
    ]
    cluster_distribution_df = pd.concat(dist_frames, ignore_index=True)

    # 5. Phân tích sâu nhóm điểm nhiễu/ngoại lai DBSCAN (cluster == -1)
    dbscan_noise_profile_df, dbscan_noise_samples_df = analyze_dbscan_noise(
        X_raw=spaces.X_raw,
        X_scaled=spaces.X_scaled,
        Z_pca_compact=spaces.Z_pca_compact,
        urls=prep.urls,
        y_true=prep.y,
        dbscan_labels=dbscan_pca_labels,
        top_n_features=15,
        top_n_urls=10,
    )

    # 6. Tạo tọa độ trực quan hóa 2D (PCA 2D & t-SNE 2D trên tập con phân tầng split_4_1 val = 2.286 mẫu)
    # Giúp hình phân tán 2D rõ nét, không bị chồng lấp điểm quá dày nhưng vẫn giữ nguyên tỷ lệ lớp & cụm
    primary_split = prep.splits["split_4_1"] if "split_4_1" in prep.splits else next(iter(prep.splits.values()))
    vis_indices = primary_split.X_val_raw.index.to_numpy()

    vis_pca_2d = spaces.Z_pca_compact.iloc[vis_indices, :2].copy()
    tsne = build_reducer("tsne", n_components=2, random_seed=random_seed)
    Z_vis_tsne = tsne.fit_transform(spaces.X_scaled.iloc[vis_indices].values)
    vis_tsne_2d = pd.DataFrame(Z_vis_tsne, columns=["tSNE1", "tSNE2"], index=vis_indices)

    artifacts = ClusteringArtifacts(
        n_samples=len(prep.X),
        n_features_scaled=spaces.X_scaled.shape[1],
        pca_compact_dim=spaces.pca_compact_dim,
        pca_one_third_dim=spaces.pca_one_third_dim,
        pca_90_dim=spaces.pca_90_dim,
        kmeans_selected_k=selected_k,
        dbscan_selected_eps=selected_eps,
        dbscan_selected_min_samples=selected_min_samples,
        spaces=spaces,
        y_true=prep.y,
        urls=prep.urls,
        kmeans_sweep_df=kmeans_sweep_df,
        dbscan_sweep_df=dbscan_sweep_df,
        comparison_df=comparison_df,
        cluster_distribution_df=cluster_distribution_df,
        dbscan_noise_profile_df=dbscan_noise_profile_df,
        dbscan_noise_samples_df=dbscan_noise_samples_df,
        kmeans_full_labels=kmeans_full_labels,
        kmeans_pca_labels=kmeans_pca_labels,
        kmeans_pca_k2_labels=kmeans_pca_k2_labels,
        kmeans_pca_k5_labels=kmeans_pca_k5_labels,
        dbscan_pca_labels=dbscan_pca_labels,
        dbscan_full_labels=dbscan_full_labels,
        kdist_pca_curves=kdist_pca_curves,
        kdist_full_curves=kdist_full_curves,
        vis_indices=vis_indices,
        vis_pca_2d=vis_pca_2d,
        vis_tsne_2d=vis_tsne_2d,
    )

    if save_outputs:
        tables_dir = repo_root / "outputs" / "tables"
        export_clustering_tables(artifacts, tables_dir)

        figures_dir = repo_root / "outputs" / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        plot_kmeans_elbow_silhouette(
            kmeans_sweep_df=kmeans_sweep_df,
            selected_k=selected_k,
            out_path=figures_dir / "fig_2_3_kmeans_elbow_silhouette.png",
        )
        plot_dbscan_kdistance(
            kdist_pca_curves=kdist_pca_curves,
            kdist_full_curves=kdist_full_curves,
            pca_dim=spaces.pca_compact_dim,
            full_dim=spaces.X_scaled.shape[1],
            selected_eps=selected_eps,
            selected_min_samples=selected_min_samples,
            out_path=figures_dir / "fig_2_3_dbscan_kdistance.png",
        )
        plot_clustering_2d_color_shape(
            Z_pca_2d=vis_pca_2d,
            Z_tsne_2d=vis_tsne_2d,
            cluster_labels=kmeans_pca_labels[vis_indices],
            y_true=prep.y.iloc[vis_indices].values,
            full_cluster_labels=kmeans_pca_labels,
            full_y_true=prep.y.values,
            pca_evr_2d=spaces.pca_compact_evr[:2],
            title_prefix=f"K-Means (k={selected_k}, trên PCA {spaces.pca_compact_dim}D)",
            out_path=figures_dir / "fig_2_3_clustering_kmeans_color_shape.png",
        )
        plot_clustering_2d_color_shape(
            Z_pca_2d=vis_pca_2d,
            Z_tsne_2d=vis_tsne_2d,
            cluster_labels=dbscan_pca_labels[vis_indices],
            y_true=prep.y.iloc[vis_indices].values,
            full_cluster_labels=dbscan_pca_labels,
            full_y_true=prep.y.values,
            pca_evr_2d=spaces.pca_compact_evr[:2],
            title_prefix=f"DBSCAN (eps={selected_eps}, min_samples={selected_min_samples}, trên PCA {spaces.pca_compact_dim}D)",
            out_path=figures_dir / "fig_2_3_clustering_dbscan_color_shape.png",
        )
        plot_cluster_composition_and_noise(
            cluster_distribution_df=cluster_distribution_df,
            noise_profile_df=dbscan_noise_profile_df,
            pca_dim=spaces.pca_compact_dim,
            selected_k=selected_k,
            selected_eps=selected_eps,
            selected_min_samples=selected_min_samples,
            out_path=figures_dir / "fig_2_3_cluster_composition_and_noise.png",
        )

    return artifacts
