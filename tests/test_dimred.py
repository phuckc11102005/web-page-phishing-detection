"""Kiểm thử đơn vị cho Mục 2.2 (Giảm chiều PCA, Factor Analysis, t-SNE & Zero Leakage)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.data.preprocess import prepare_preprocessed_data
from src.features.dimensionality_reduction import (
    compute_one_third_dim,
    fit_transform_split,
)


@pytest.fixture(scope="module")
def primary_split():
    cfg = load_config(REPO_ROOT / "configs" / "experiment_config.yaml")
    raw_path = REPO_ROOT / cfg["dataset"]["raw_path"]
    if not raw_path.exists():
        pytest.skip("Chưa có dữ liệu gốc data/raw/dataset_phishing.csv để chạy kiểm thử.")
    prep = prepare_preprocessed_data(cfg, REPO_ROOT)
    return prep.splits["split_4_1"]


def test_compute_one_third_dim() -> None:
    assert compute_one_third_dim(81) == 27
    assert compute_one_third_dim(87) == 29


def test_pca_zero_leakage_and_variance_threshold(primary_split) -> None:
    """Kiểm chứng PCA chỉ fit trên tập train và đạt >= 90% phương sai giải thích."""
    pca_90 = fit_transform_split(primary_split, method="pca", n_components=0.90, random_seed=42)
    assert pca_90.X_train_reduced.shape[0] == len(primary_split.X_train_scaled)
    assert pca_90.X_val_reduced.shape[0] == len(primary_split.X_val_scaled)
    assert pca_90.X_train_reduced.shape[1] == pca_90.X_val_reduced.shape[1]
    assert np.sum(pca_90.reducer.explained_variance_ratio_) >= 0.90

    # Zero leakage: PCA mean_ phải khớp X_train_scaled (≈ 0)
    np.testing.assert_allclose(pca_90.reducer.mean_, primary_split.X_train_scaled.mean(axis=0).values, atol=1e-10)
    assert pca_90.train_recon_mse >= 0.0
    assert pca_90.val_recon_mse >= 0.0


def test_factor_analysis_one_third_dim(primary_split) -> None:
    """Kiểm chứng Factor Analysis hoạt động chuẩn trên mốc 1/3 chiều và không rò rỉ dữ liệu."""
    k_1_3 = compute_one_third_dim(primary_split.X_train_scaled.shape[1])
    fa_res = fit_transform_split(primary_split, method="factor_analysis", n_components=k_1_3, random_seed=42)
    assert fa_res.n_components == k_1_3
    assert fa_res.X_train_reduced.shape == (len(primary_split.X_train_scaled), k_1_3)
    assert fa_res.X_val_reduced.shape == (len(primary_split.X_val_scaled), k_1_3)
    assert not fa_res.X_train_reduced.isna().any().any()
    assert not fa_res.X_val_reduced.isna().any().any()
    np.testing.assert_allclose(fa_res.reducer.mean_, primary_split.X_train_scaled.mean(axis=0).values, atol=1e-10)
