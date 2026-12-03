"""Kiểm thử đơn vị cho Mục 2.3 (Phân cụm không giám sát: K-Means & DBSCAN)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clustering.cluster_models import (
    analyze_dbscan_noise,
    compute_cluster_label_distribution,
    compute_k_distance_curves,
    prepare_unsupervised_spaces,
    run_dbscan_sweep,
    run_kmeans_sweep,
)
from src.config import load_config
from src.data.preprocess import prepare_preprocessed_data
from src.evaluation.metrics import compute_cluster_purity, evaluate_clustering


@pytest.fixture(scope="module")
def clustering_context():
    cfg = load_config(REPO_ROOT / "configs" / "experiment_config.yaml")
    raw_path = REPO_ROOT / cfg["dataset"]["raw_path"]
    if not raw_path.exists():
        pytest.skip("Chưa có dữ liệu gốc data/raw/dataset_phishing.csv để chạy kiểm thử.")
    prep = prepare_preprocessed_data(cfg, REPO_ROOT)
    spaces = prepare_unsupervised_spaces(prep.X, cfg)
    return cfg, prep, spaces


def test_unsupervised_spaces_exclude_url_and_status(clustering_context) -> None:
    """Đảm bảo cột `url` và nhãn `status` bị loại bỏ hoàn toàn trước khi phân cụm."""
    cfg, prep, spaces = clustering_context
    assert "url" not in spaces.X_scaled.columns
    assert "status" not in spaces.X_scaled.columns
    assert spaces.X_scaled.shape == prep.X.shape
    assert spaces.Z_pca_compact.shape == (len(prep.X), 6)
    assert spaces.Z_pca_one_third.shape == (len(prep.X), 27)
    assert spaces.pca_90_evr_sum >= 0.90

    # Nếu cố tình đưa cột `status` vào phải báo lỗi ngay
    bad_X = prep.X.copy()
    bad_X["status"] = prep.y.values
    with pytest.raises(ValueError):
        prepare_unsupervised_spaces(bad_X, cfg)


def test_evaluate_clustering_metrics_and_purity() -> None:
    """Kiểm chứng tính đúng đắn của các độ đo nội tại & đối chiếu nhãn (Purity, ARI, NMI, Homogeneity)."""
    X_toy = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 5.0], [5.1, 5.0], [5.0, 5.1]])
    y_true = np.array([0, 0, 0, 1, 1, 1])
    c_pred = np.array([1, 1, 1, 0, 0, 0])

    assert compute_cluster_purity(y_true, c_pred) == pytest.approx(1.0)
    m = evaluate_clustering(X_toy, c_pred, y_true=y_true)
    assert m["silhouette"] > 0.90
    assert m["davies_bouldin"] < 0.10
    assert m["ari"] == pytest.approx(1.0)
    assert m["nmi"] == pytest.approx(1.0)
    assert m["homogeneity"] == pytest.approx(1.0)
    assert m["purity"] == pytest.approx(1.0)


def test_kmeans_sweep_and_pca_improves_silhouette(clustering_context) -> None:
    """Kiểm chứng K-Means chạy đủ k=[2..6] và giảm chiều PCA cải thiện độ tách cụm nội tại (Silhouette)."""
    _, prep, spaces = clustering_context
    sweep_df, labels_map = run_kmeans_sweep(
        spaces=spaces,
        y_true=prep.y,
        k_candidates=[2, 3, 4, 5, 6],
        selected_k=3,
        random_seed=42,
    )
    assert set(sweep_df["k"].unique()) == {2, 3, 4, 5, 6}
    assert {"Full_Scaled", "PCA_90pct", "PCA_1_3_Dim", "PCA_Compact"} == set(sweep_df["space_key"].unique())

    full_k3 = sweep_df[(sweep_df["space_key"] == "Full_Scaled") & (sweep_df["k"] == 3)].iloc[0]
    pca_k3 = sweep_df[(sweep_df["space_key"] == "PCA_Compact") & (sweep_df["k"] == 3)].iloc[0]
    assert pca_k3["silhouette"] > full_k3["silhouette"]
    assert pca_k3["davies_bouldin"] < full_k3["davies_bouldin"]
    assert pca_k3["purity"] > 0.70

    # Phân bố tỷ lệ legitimate/phishing tổng đúng bằng số mẫu
    dist_df = compute_cluster_label_distribution(
        labels_map[("PCA_Compact", 3)], prep.y, "K-Means (k=3)", "PCA 6D"
    )
    assert int(dist_df["n_samples"].sum()) == len(prep.y)


def test_dbscan_kdistance_and_noise_outlier_enrichment(clustering_context) -> None:
    """Kiểm chứng DBSCAN trên PCA 6D tránh lời nguyền số chiều và nhóm nhiễu -1 giàu URL phishing."""
    _, prep, spaces = clustering_context
    kdist = compute_k_distance_curves(spaces.Z_pca_compact.values, [10, 20])
    assert len(kdist[20]) == len(prep.X)
    assert np.all(np.diff(kdist[20]) >= -1e-12)

    db_df, pca_labels, full_labels = run_dbscan_sweep(
        spaces=spaces,
        y_true=prep.y,
        eps_candidates=[1.5, 2.0, 2.5],
        selected_eps=2.0,
        selected_min_samples=20,
    )
    assert len(db_df) >= 5
    # Trên 81D với eps=2.5, đa số mẫu bị biến thành nhiễu (lời nguyền số chiều)
    full_noise_pct = float((full_labels == -1).mean() * 100.0)
    pca_noise_pct = float((pca_labels == -1).mean() * 100.0)
    assert full_noise_pct > 70.0
    assert 1.0 < pca_noise_pct < 20.0

    # Nhóm điểm nhiễu (-1) trên PCA 6D tập trung rất cao URL phishing (>85%)
    noise_phish_pct = float(prep.y.values[pca_labels == -1].mean() * 100.0)
    assert noise_phish_pct > 85.0

    profile_df, samples_df = analyze_dbscan_noise(
        X_raw=spaces.X_raw,
        X_scaled=spaces.X_scaled,
        Z_pca_compact=spaces.Z_pca_compact,
        urls=prep.urls,
        y_true=prep.y,
        dbscan_labels=pca_labels,
    )
    assert len(profile_df) == 15
    assert len(samples_df) == 10
