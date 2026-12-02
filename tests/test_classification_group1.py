"""Kiểm thử đơn vị cho Mục 2.4 (Phân loại Nhóm 1: GaussianNB & Decision Tree)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classification.classifiers import (
    evaluate_binary_classifier,
    run_dt_overfitting_and_pruning_study,
    run_gnb_smoothing_sweep,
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


def test_dt_pruning_reduces_overfitting_gap(primary_split) -> None:
    """Đảm bảo cắt tỉa Decision Tree giảm rõ rệt khoảng cách Overfitting (Train - Val) và số lá."""
    _, pruning_df = run_dt_overfitting_and_pruning_study(primary_split, random_seed=42)
    unpruned = pruning_df.iloc[0]
    pruned = pruning_df.iloc[3]  # depth=10, leaf=5, ccp=0.001

    assert unpruned["train_f1"] > 0.99
    assert pruned["tree_leaves"] < unpruned["tree_leaves"]
    assert pruned["overfit_gap_f1"] < unpruned["overfit_gap_f1"]


def test_gnb_smoothing_sweep_returns_valid_metrics(primary_split) -> None:
    """Đảm bảo khảo sát var_smoothing trả về đầy đủ chỉ số Train/Val hợp lệ."""
    sweep_df, best_vs = run_gnb_smoothing_sweep(primary_split)
    assert best_vs in sweep_df["var_smoothing"].values
    assert (sweep_df["val_roc_auc"] > 0.70).all()
    assert (sweep_df["val_f1"] > 0.50).all()


def test_decision_tree_outperforms_gnb_on_full_features(primary_split) -> None:
    """Đảm bảo Decision Tree (phi tuyến) đạt F1/AUC cao hơn GaussianNB trên tập đặc trưng đầy đủ."""
    gnb = evaluate_binary_classifier(
        GaussianNB(var_smoothing=1e-2),
        "GNB",
        primary_split.X_train_scaled.values,
        primary_split.y_train.values,
        primary_split.X_val_scaled.values,
        primary_split.y_val.values,
        "split_4_1",
        "Full_Raw_Scaled",
    )
    dt = evaluate_binary_classifier(
        DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, ccp_alpha=0.001, random_state=42),
        "DT",
        primary_split.X_train_scaled.values,
        primary_split.y_train.values,
        primary_split.X_val_scaled.values,
        primary_split.y_val.values,
        "split_4_1",
        "Full_Raw_Scaled",
    )
    assert dt.metrics_row["val_f1"] > gnb.metrics_row["val_f1"]
    assert dt.metrics_row["val_roc_auc"] > gnb.metrics_row["val_roc_auc"]
