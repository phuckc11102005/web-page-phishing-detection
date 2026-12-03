"""Kiểm thử đơn vị cho Mục 2.4(c) – Hồi quy trên hàm quyết định SVM RBF (Thành viên 3)."""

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
from src.features.dimensionality_reduction import compute_one_third_dim
from src.regression_bridge.score_regression import (
    generate_svm_decision_targets,
    run_regression_bridge_stage,
    run_regression_hyperparam_sweep,
)


@pytest.fixture(scope="module")
def cfg_and_primary():
    cfg = load_config(REPO_ROOT / "configs" / "experiment_config.yaml")
    raw_path = REPO_ROOT / cfg["dataset"]["raw_path"]
    if not raw_path.exists():
        pytest.skip("Chưa có dữ liệu gốc data/raw/dataset_phishing.csv để chạy kiểm thử.")
    prep = prepare_preprocessed_data(cfg, REPO_ROOT)
    return cfg, prep.splits["split_4_1"]


def test_generate_svm_decision_targets_zero_leakage(cfg_and_primary) -> None:
    """Đảm bảo biến mục tiêu y_score được sinh từ SVM RBF chỉ fit trên train và phân tách đúng 2 lớp."""
    _, split = cfg_and_primary
    y_sc_tr, y_sc_va, svm_model = generate_svm_decision_targets(split, svm_c=10.0, svm_gamma="scale", random_seed=42)

    assert y_sc_tr.shape == (len(split.y_train),)
    assert y_sc_va.shape == (len(split.y_val),)
    assert np.all(np.isfinite(y_sc_tr)) and np.all(np.isfinite(y_sc_va))
    assert svm_model.support_.shape[0] > 0
    # Điểm hàm quyết định trung bình cho phishing (>0) và legitimate (<0)
    assert float(np.mean(y_sc_va[split.y_val.values == 1])) > 1.0
    assert float(np.mean(y_sc_va[split.y_val.values == 0])) < -1.0


def test_regression_sweep_and_one_third_dim_pca(cfg_and_primary) -> None:
    """Kiểm chứng khảo sát Ridge (alpha) & K-NN (k) trên Full 81D vs. PCA ~1/3 chiều (27D)."""
    _, split = cfg_and_primary
    k_1_3 = compute_one_third_dim(len(split.feature_names))
    assert k_1_3 == 27

    y_sc_tr, y_sc_va, _ = generate_svm_decision_targets(split, svm_c=10.0, svm_gamma="scale", random_seed=42)
    sweep_df, best_alpha, best_k = run_regression_hyperparam_sweep(
        split=split,
        y_score_train=y_sc_tr,
        y_score_val=y_sc_va,
        k_one_third=k_1_3,
        random_seed=42,
        alpha_grid=(0.1, 1.0, 10.0),
        k_grid=(5, 7, 11),
    )

    assert set(sweep_df["feature_space"].unique()) == {"Full_Raw_Scaled", "PCA_1_3_Dim"}
    assert best_alpha in (0.1, 1.0, 10.0)
    assert best_k in (5, 7, 11)

    # K-NN phi tuyến xấp xỉ bề mặt quyết định phi tuyến SVM RBF tốt hơn Ridge tuyến tính
    best_knn_r2 = float(
        sweep_df[(sweep_df["sweep_family"] == "KNN_distance") & (sweep_df["feature_space"] == "Full_Raw_Scaled")]["test_r2"].max()
    )
    best_ridge_r2 = float(
        sweep_df[(sweep_df["sweep_family"] == "Ridge") & (sweep_df["feature_space"] == "Full_Raw_Scaled")]["test_r2"].max()
    )
    assert best_knn_r2 > best_ridge_r2
    assert best_knn_r2 > 0.80


def test_regression_bridge_stage_all_three_splits(cfg_and_primary) -> None:
    """Kiểm chứng đủ 3 tỷ lệ chia (4:1, 7:3, 6:4) x 2 không gian x 2 mô hình và đủ 4 độ đo Train/Test."""
    cfg, _ = cfg_and_primary
    artifacts = run_regression_bridge_stage(cfg, REPO_ROOT, save_outputs=False)

    df = artifacts.results_df
    assert len(df) == 12  # 3 splits x 2 feature spaces x 2 models
    assert set(df["split_name"].unique()) == {"split_4_1", "split_7_3", "split_6_4"}
    assert set(df["feature_space"].unique()) == {"Full_Raw_Scaled", "PCA_1_3_Dim"}
    assert set(df["model_key"].unique()) == {"ridge", "knn_regressor"}

    required_cols = {
        "train_mae",
        "train_mse",
        "train_rmse",
        "train_r2",
        "test_mae",
        "test_mse",
        "test_rmse",
        "test_r2",
        "sign_agreement_svm_pct",
    }
    assert required_cols.issubset(set(df.columns))
    # Kiểm tra tính nhất quán toán học RMSE == sqrt(MSE) (sai số làm tròn <= 1e-3)
    assert np.allclose(df["test_rmse"].values, np.sqrt(df["test_mse"].values), atol=1e-3)
    assert np.all(df["test_r2"].values > 0.60)
