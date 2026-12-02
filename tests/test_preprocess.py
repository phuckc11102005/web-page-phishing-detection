"""Kiểm thử đơn vị cho Mục 2.1 (Tiền xử lý, chia phân tầng và chống rò rỉ dữ liệu)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.data.preprocess import (
    EXTERNAL_FEATURES,
    HTML_FEATURES,
    URL_FEATURES,
    prepare_preprocessed_data,
)


@pytest.fixture(scope="module")
def preprocess_artifacts():
    cfg = load_config(REPO_ROOT / "configs" / "experiment_config.yaml")
    raw_path = REPO_ROOT / cfg["dataset"]["raw_path"]
    if not raw_path.exists():
        pytest.skip("Chưa có dữ liệu gốc data/raw/dataset_phishing.csv để chạy kiểm thử.")
    return prepare_preprocessed_data(cfg, REPO_ROOT)


def test_feature_groups_partition_87_columns(preprocess_artifacts) -> None:
    """Đảm bảo 3 nhóm URL (56) + HTML (24) + External (7) bao phủ đủ 87 cột đặc trưng gốc."""
    assert len(URL_FEATURES) == 56
    assert len(HTML_FEATURES) == 24
    assert len(EXTERNAL_FEATURES) == 7
    assert preprocess_artifacts.overview["n_cols_raw"] == 89
    assert preprocess_artifacts.overview["unmapped_features"] == []


def test_url_separated_and_labels_encoded(preprocess_artifacts) -> None:
    """Đảm bảo cột `url` không nằm trong X và nhãn `status` được mã hóa nhị phân 0/1."""
    assert "url" not in preprocess_artifacts.X.columns
    assert "status" not in preprocess_artifacts.X.columns
    assert set(preprocess_artifacts.y.unique()) == {0, 1}
    assert preprocess_artifacts.urls.nunique() == len(preprocess_artifacts.urls)


def test_zero_variance_columns_removed(preprocess_artifacts) -> None:
    """Đảm bảo không còn cột phương sai bằng 0 trong ma trận đặc trưng X sau làm sạch."""
    dropped = preprocess_artifacts.cleaning_summary["dropped_zero_variance_cols"]
    assert len(dropped) == 6
    assert all(preprocess_artifacts.X[col].nunique() > 1 for col in preprocess_artifacts.X.columns)
    assert preprocess_artifacts.X.shape[1] == 81


def test_three_stratified_splits_and_zero_leakage(preprocess_artifacts) -> None:
    """Kiểm chứng đủ 3 tỷ lệ 4:1, 7:3, 6:4, bảo toàn phân tầng và StandardScaler chỉ fit trên train."""
    expected_splits = {"split_4_1": 0.20, "split_7_3": 0.30, "split_6_4": 0.40}
    assert set(preprocess_artifacts.splits.keys()) == set(expected_splits.keys())

    full_mean = preprocess_artifacts.X.mean(axis=0).values
    overall_phish_rate = float(preprocess_artifacts.y.mean())

    for name, expected_test_size in expected_splits.items():
        sp = preprocess_artifacts.splits[name]
        n_total = len(preprocess_artifacts.X)

        # Kiểm tra tỷ lệ kích thước và không chồng lấn chỉ số
        assert len(sp.X_train_raw) + len(sp.X_val_raw) == n_total
        assert abs(len(sp.X_val_raw) / n_total - expected_test_size) < 0.002
        assert set(sp.X_train_raw.index).isdisjoint(set(sp.X_val_raw.index))

        # Kiểm tra bảo toàn phân tầng (stratify=y)
        assert abs(float(sp.y_train.mean()) - overall_phish_rate) < 0.005
        assert abs(float(sp.y_val.mean()) - overall_phish_rate) < 0.005

        # Kiểm tra ZERO DATA LEAKAGE: scaler.mean_ phải khớp tuyệt đối X_train_raw, KHÔNG khớp toàn tập
        np.testing.assert_allclose(sp.scaler.mean_, sp.X_train_raw.mean(axis=0).values, rtol=1e-6, atol=1e-6)
        assert not np.allclose(sp.scaler.mean_, full_mean, rtol=1e-6, atol=1e-6)

        # Trên tập train đã chuẩn hóa: mean ≈ 0 và std(ddof=0) ≈ 1
        np.testing.assert_allclose(sp.X_train_scaled.mean(axis=0).values, 0.0, atol=1e-10)
        np.testing.assert_allclose(sp.X_train_scaled.std(axis=0, ddof=0).values, 1.0, atol=1e-6)
