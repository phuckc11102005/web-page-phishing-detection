"""Kiểm thử đơn vị cho Mục 2.4(a, b) – Phân loại Nhóm 3: SVM Kernel RBF & SVM Linear (Thành viên 3)."""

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
    _fit_eval_svm,
    analyze_svm_margin_and_errors,
    run_svm_c_gamma_sweep,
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


def test_svm_c_gamma_sweep_underfit_optimal_overfit(primary_split) -> None:
    """Đảm bảo khảo sát (C, gamma) đủ chỉ số Train/Val, #SV, độ trễ và phản ánh rõ Overfit ở (C=100, gamma=0.1)."""
    sweep_df, best_c, best_gamma = run_svm_c_gamma_sweep(
        primary_split,
        c_grid=[0.1, 1.0, 10.0, 100.0],
        gamma_grid=["scale", 0.1],
        random_seed=42,
    )
    assert len(sweep_df) == 8
    assert best_c in sweep_df["C"].values
    assert str(best_gamma) in set(sweep_df["gamma_param"].astype(str))

    required_cols = {
        "train_accuracy",
        "val_accuracy",
        "train_f1",
        "val_f1",
        "train_roc_auc",
        "val_roc_auc",
        "val_pr_auc",
        "overfit_gap_f1",
        "n_support_vectors",
        "sv_ratio_pct",
        "fit_time_ms",
        "infer_time_ms",
        "infer_us_per_url",
        "diagnosis_regime",
    }
    assert required_cols.issubset(set(sweep_df.columns))

    opt_row = sweep_df[sweep_df["diagnosis_regime"] == "Optimal (Tối ưu)"].iloc[0]
    overfit_row = sweep_df[
        (sweep_df["gamma_param"] == "0.1") & (np.isclose(sweep_df["C"], 100.0))
    ].iloc[0]
    underfit_row = sweep_df[
        (sweep_df["gamma_param"] == "scale") & (np.isclose(sweep_df["C"], 0.1))
    ].iloc[0]

    assert opt_row["val_f1"] > 0.94
    assert opt_row["val_roc_auc"] > 0.985
    # C lớn + gamma lớn -> Train F1 gần 1.0 và Overfit gap lớn hơn rõ rệt vùng tối ưu
    assert overfit_row["train_f1"] > 0.995
    assert overfit_row["overfit_gap_f1"] > opt_row["overfit_gap_f1"]
    assert overfit_row["n_support_vectors"] > opt_row["n_support_vectors"]
    # C nhỏ (0.1) có Validation F1 thấp hơn cấu hình tối ưu (Regularization mạnh -> biên rộng/underfit nhẹ)
    assert underfit_row["val_f1"] < opt_row["val_f1"]


def test_svm_rbf_vs_linear_and_feature_spaces(primary_split) -> None:
    """Kiểm chứng kernel phi tuyến RBF vượt trội SVM Linear và Full > PCA/FA > URL-Only."""
    spaces = _build_feature_spaces_for_split(primary_split, variance_threshold=0.90, random_seed=42)
    y_tr = primary_split.y_train.values
    y_va = primary_split.y_val.values

    ev_rbf_full = _fit_eval_svm(
        "rbf", 10.0, "scale", "SVM_RBF_Full",
        spaces["Full_Raw_Scaled"][0], y_tr, spaces["Full_Raw_Scaled"][1], y_va,
        primary_split.split_name, "Full_Raw_Scaled", 42,
    )
    ev_lin_full = _fit_eval_svm(
        "linear", 1.0, "scale", "SVM_Linear_Full",
        spaces["Full_Raw_Scaled"][0], y_tr, spaces["Full_Raw_Scaled"][1], y_va,
        primary_split.split_name, "Full_Raw_Scaled", 42,
    )
    ev_rbf_pca = _fit_eval_svm(
        "rbf", 10.0, "scale", "SVM_RBF_PCA",
        spaces["PCA_90pct"][0], y_tr, spaces["PCA_90pct"][1], y_va,
        primary_split.split_name, "PCA_90pct", 42,
    )
    ev_rbf_fa = _fit_eval_svm(
        "rbf", 10.0, "scale", "SVM_RBF_FA",
        spaces["FactorAnalysis_1_3"][0], y_tr, spaces["FactorAnalysis_1_3"][1], y_va,
        primary_split.split_name, "FactorAnalysis_1_3", 42,
    )
    ev_rbf_url = _fit_eval_svm(
        "rbf", 10.0, "scale", "SVM_RBF_URL",
        spaces["URL_Only_Scaled"][0], y_tr, spaces["URL_Only_Scaled"][1], y_va,
        primary_split.split_name, "URL_Only_Scaled", 42,
    )

    # RBF phi tuyến cải thiện rõ rệt so với Linear trên dữ liệu bảng đa tương tác
    assert ev_rbf_full.metrics_row["val_f1"] > ev_lin_full.metrics_row["val_f1"]
    assert ev_rbf_full.metrics_row["val_roc_auc"] > ev_lin_full.metrics_row["val_roc_auc"]
    # Full 81D (tường lửa sâu) vượt trội URL-Only 55D (phát hiện sớm)
    assert ev_rbf_full.metrics_row["val_f1"] > ev_rbf_url.metrics_row["val_f1"]
    assert ev_rbf_pca.metrics_row["val_roc_auc"] > 0.98
    assert ev_rbf_fa.metrics_row["val_roc_auc"] > 0.97
    assert ev_rbf_url.metrics_row["val_roc_auc"] > 0.94
    assert ev_rbf_full.metrics_row["n_support_vectors"] > 0
    assert ev_rbf_full.metrics_row["infer_us_per_url"] > 0


def test_svm_margin_and_error_analysis(primary_split) -> None:
    """Kiểm chứng thống kê biên quyết định `decision_function(X)` và hồ sơ lỗi TN/FP/FN/TP."""
    spaces = _build_feature_spaces_for_split(primary_split, variance_threshold=0.90, random_seed=42)
    y_tr = primary_split.y_train.values
    y_va = primary_split.y_val.values

    ev_rbf_full = _fit_eval_svm(
        "rbf", 10.0, "scale", "SVM_RBF_Full",
        spaces["Full_Raw_Scaled"][0], y_tr, spaces["Full_Raw_Scaled"][1], y_va,
        primary_split.split_name, "Full_Raw_Scaled", 42,
    )
    ev_lin_full = _fit_eval_svm(
        "linear", 1.0, "scale", "SVM_Linear_Full",
        spaces["Full_Raw_Scaled"][0], y_tr, spaces["Full_Raw_Scaled"][1], y_va,
        primary_split.split_name, "Full_Raw_Scaled", 42,
    )
    ev_rbf_url = _fit_eval_svm(
        "rbf", 10.0, "scale", "SVM_RBF_URL",
        spaces["URL_Only_Scaled"][0], y_tr, spaces["URL_Only_Scaled"][1], y_va,
        primary_split.split_name, "URL_Only_Scaled", 42,
    )

    margin_summary, margin_outcomes, error_cases = analyze_svm_margin_and_errors(
        split=primary_split,
        eval_rbf_full=ev_rbf_full,
        eval_linear_full=ev_lin_full,
        eval_rbf_url=ev_rbf_url,
        top_n_each=5,
    )

    assert len(margin_summary) == 3
    rbf_row = margin_summary.iloc[0]
    assert rbf_row["legit_score_mean"] < 0.0
    assert rbf_row["phish_score_mean"] > 0.0
    assert rbf_row["mean_margin_separation"] > 2.0

    assert int(margin_outcomes["count"].sum()) == len(primary_split.y_val)
    assert len(error_cases) <= 10
    assert len(error_cases) > 0
