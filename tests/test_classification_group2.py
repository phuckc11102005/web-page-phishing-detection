"""Kiểm thử đơn vị cho Mục 2.4(a, b) – Phân loại Nhóm 2: Logistic Regression (Thành viên 2)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.classifiers import (
    _build_feature_spaces_for_split,
    _fit_eval_logreg,
    analyze_logreg_errors,
    analyze_logreg_length_sensitivity,
    extract_logreg_coefficients,
    run_logreg_regularization_sweep,
)
from src.config import load_config
from src.data.preprocess import prepare_preprocessed_data


@pytest.fixture(scope="module")
def primary_split():
    cfg = load_config(REPO_ROOT / "configs" / "experiment_config.yaml")
    raw_path = REPO_ROOT / cfg["dataset"]["raw_path"]
    if not raw_path.exists():
        pytest.skip("Chưa có dữ liệu gốc data/raw/dataset_phishing.csv để chạy kiểm thử.")
    return prepare_preprocessed_data(cfg, REPO_ROOT).splits["split_4_1"]


def test_logreg_regularization_sweep_l1_sparsity_and_performance(primary_split) -> None:
    """Đảm bảo khảo sát L2/L1 trả đủ chỉ số, L1 tạo trọng số thưa và không bị Overfit nặng."""
    sweep_df, best_c_l2, best_c_l1 = run_logreg_regularization_sweep(
        primary_split,
        c_grid=[0.01, 0.1, 1.0, 10.0, 100.0],
        random_seed=42,
    )
    assert set(sweep_df["penalty"].unique()) == {"L2", "L1"}
    assert best_c_l2 in sweep_df["C"].values
    assert best_c_l1 in sweep_df["C"].values

    # L2 luôn giữ mật độ đặc trưng dày đặc; L1 ở C=0.1 loại bỏ ít nhất 15% đặc trưng mà vẫn giữ AUC > 0.97
    l1_compact = sweep_df[(sweep_df["penalty"] == "L1") & (np.isclose(sweep_df["C"], 0.1))].iloc[0]
    l2_tuned = sweep_df[(sweep_df["penalty"] == "L2") & (np.isclose(sweep_df["C"], best_c_l2))].iloc[0]
    assert l1_compact["sparsity_pct"] >= 15.0
    assert l1_compact["val_roc_auc"] > 0.97
    assert l2_tuned["val_f1"] > 0.92
    assert l2_tuned["val_roc_auc"] > 0.97
    assert abs(l2_tuned["overfit_gap_f1"]) < 0.03


def test_logreg_feature_spaces_and_browser_latency(primary_split) -> None:
    """Kiểm chứng Full > PCA/FA > URL-Only về độ chính xác và suy luận siêu nhanh cho trình duyệt."""
    spaces = _build_feature_spaces_for_split(primary_split, variance_threshold=0.90, random_seed=42)
    results = {}
    for space_name, (X_tr, X_va) in spaces.items():
        results[space_name] = _fit_eval_logreg(
            penalty="l2",
            C=1.0,
            model_name=f"LogReg_{space_name}",
            X_train=X_tr,
            y_train=primary_split.y_train.values,
            X_val=X_va,
            y_val=primary_split.y_val.values,
            split_name=primary_split.split_name,
            feature_space=space_name,
            random_seed=42,
        )

    assert results["Full_Raw_Scaled"].metrics_row["val_f1"] > results["URL_Only_Scaled"].metrics_row["val_f1"]
    assert results["PCA_90pct"].metrics_row["val_roc_auc"] > 0.96
    assert results["FactorAnalysis_1_3"].metrics_row["val_roc_auc"] > 0.95
    assert results["URL_Only_Scaled"].metrics_row["val_roc_auc"] > 0.90
    # Tốc độ suy luận tuyến tính phù hợp tầng lọc trình duyệt (< 100 us / URL)
    assert results["URL_Only_Scaled"].metrics_row["infer_us_per_url"] < 100.0


def test_logreg_coefficients_length_sensitivity_and_error_analysis(primary_split) -> None:
    """Kiểm chứng trích xuất trọng số w_j, độ nhạy length_url và phân tích lỗi FP/FN."""
    spaces = _build_feature_spaces_for_split(primary_split, variance_threshold=0.90, random_seed=42)
    ev_full_l2 = _fit_eval_logreg(
        "l2", 1.0, "L2", *spaces["Full_Raw_Scaled"][0:1],
        primary_split.y_train.values, spaces["Full_Raw_Scaled"][1],
        primary_split.y_val.values, primary_split.split_name, "Full_Raw_Scaled", 42
    )
    ev_full_l1 = _fit_eval_logreg(
        "l1", 1.0, "L1", spaces["Full_Raw_Scaled"][0],
        primary_split.y_train.values, spaces["Full_Raw_Scaled"][1],
        primary_split.y_val.values, primary_split.split_name, "Full_Raw_Scaled", 42
    )
    ev_full_l1_c = _fit_eval_logreg(
        "l1", 0.1, "L1c", spaces["Full_Raw_Scaled"][0],
        primary_split.y_train.values, spaces["Full_Raw_Scaled"][1],
        primary_split.y_val.values, primary_split.split_name, "Full_Raw_Scaled", 42
    )
    ev_url = _fit_eval_logreg(
        "l2", 1.0, "URL", spaces["URL_Only_Scaled"][0],
        primary_split.y_train.values, spaces["URL_Only_Scaled"][1],
        primary_split.y_val.values, primary_split.split_name, "URL_Only_Scaled", 42
    )

    coef_df = extract_logreg_coefficients(
        ev_full_l2.fitted_model,
        ev_full_l1.fitted_model,
        ev_full_l1_c.fitted_model,
        primary_split.feature_names,
    )
    assert len(coef_df) == len(primary_split.feature_names)
    assert (coef_df["coef_l2"] > 0).any() and (coef_df["coef_l2"] < 0).any()

    len_df = analyze_logreg_length_sensitivity(primary_split, ev_full_l2, ev_url)
    assert len(len_df) == 10  # 2 không gian x 5 khoảng length_url
    full_total = int(len_df[len_df["model_space"].str.contains("Full")]["n_samples"].sum())
    assert full_total == len(primary_split.y_val)

    err_profile, err_cases = analyze_logreg_errors(primary_split, ev_full_l2, top_n_each=5)
    assert int(err_profile["count"].sum()) == len(primary_split.y_val)
    assert len(err_cases) == 10
