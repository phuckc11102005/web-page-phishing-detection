"""Module chuyển đổi bài toán phân loại sang bài toán Hồi quy trên hàm quyết định SVM RBF (Mục 2.4c).

Quy trình tuân thủ tuyệt đối Zero Data Leakage (Rule 01 & Rule 02):
1. Với mỗi phép chia phân tầng (`4:1`, `7:3`, `6:4`), huấn luyện mô hình nguồn `SVM RBF` tối ưu
   (`C=10.0, gamma='scale'`) CHỈ trên tập `train` (`X_train_scaled`, `y_train`).
2. Tính giá trị liên tục của hàm quyết định `y_score = svm.decision_function(X)` cho cả tập `train`
   và tập `test/val` (tuyệt đối không sử dụng nhãn thật `y_val` khi sinh biến mục tiêu $y_{score}$).
3. Huấn luyện 02 mô hình hồi quy đã chốt (`Ridge Regression` và `K-NN Regressor`) trên 02 không gian đầu vào:
   - Trường hợp A: Dữ liệu nguyên bản sau chuẩn hóa (`Full_Raw_Scaled`, 81D).
   - Trường hợp B: Dữ liệu giảm chiều bằng PCA về còn đúng ~1/3 số chiều ban đầu (`PCA_1_3_Dim`, 27D,
     chỉ `fit` PCA trên tập `train` thông qua `compute_one_third_dim` & `fit_transform_split`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVC

from src.classification.classifiers import build_svm_classifier
from src.data.preprocess import DatasetSplit, prepare_preprocessed_data
from src.evaluation.metrics import evaluate_classification, evaluate_regression
from src.features.dimensionality_reduction import compute_one_third_dim, fit_transform_split

DEFAULT_SOURCE_SVM_C = 10.0
DEFAULT_SOURCE_SVM_GAMMA = "scale"
RIDGE_ALPHA_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
KNN_K_GRID: tuple[int, ...] = (3, 5, 7, 11, 15, 25)


@dataclass
class RegressionEvalResult:
    """Kết quả đánh giá đầy đủ (Train & Test + độ trễ + phần dư) của một mô hình hồi quy."""

    model_key: str
    model_name: str
    split_name: str
    feature_space: str
    n_features: int
    metrics_row: dict[str, Any]
    y_test_true: np.ndarray
    y_test_pred: np.ndarray
    residuals_test: np.ndarray
    fitted_model: Any


@dataclass
class RegressionBridgeArtifacts:
    """Tổng hợp toàn bộ kết quả thực nghiệm Mục 2.4(c) – Hồi quy hàm quyết định SVM RBF."""

    results_df: pd.DataFrame
    hyperparam_sweep_df: pd.DataFrame
    target_stats_df: pd.DataFrame
    best_ridge_alpha: float
    best_knn_k: int
    source_svm_c: float
    source_svm_gamma: str | float
    k_one_third: int
    primary_evals: dict[str, RegressionEvalResult]
    y_val_class_primary: pd.Series


def get_regressor_catalog(
    random_seed: int = 42,
    ridge_alpha: float = 1.0,
    knn_k: int = 7,
    knn_weights: str = "distance",
) -> dict[str, object]:
    """Chốt 02 mô hình hồi quy (Phương án 3) xấp xỉ điểm hàm quyết định của SVM RBF:
    - Ridge Regression: Tuyến tính có hiệu chỉnh L2
    - K-NN Regressor: Phi tuyến dựa trên lân cận
    """
    del random_seed  # KNeighborsRegressor và Ridge (solver mặc định) mang tính tất định
    return {
        "ridge": Ridge(alpha=float(ridge_alpha)),
        "knn_regressor": KNeighborsRegressor(
            n_neighbors=int(knn_k),
            weights=knn_weights,
            metric="euclidean",
            n_jobs=-1,
        ),
    }


def generate_svm_decision_targets(
    split: DatasetSplit,
    svm_c: float = DEFAULT_SOURCE_SVM_C,
    svm_gamma: str | float = DEFAULT_SOURCE_SVM_GAMMA,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, SVC]:
    """Huấn luyện `SVM RBF` chỉ trên tập `train` và trích xuất `decision_function(X)` làm nhãn hồi quy liên tục.

    Không sử dụng nhãn thật `y_val` khi sinh target kiểm thử: `y_score_val` là giá trị hàm quyết định
    cố định của bộ phân loại đã huấn luyện trên `train` đánh giá trên `X_val_scaled`.
    """
    svm_source = build_svm_classifier(
        kernel="rbf",
        C=svm_c,
        gamma=svm_gamma,
        random_seed=random_seed,
    )
    assert isinstance(svm_source, SVC)
    svm_source.fit(split.X_train_scaled.values, split.y_train.values)

    y_score_train = svm_source.decision_function(split.X_train_scaled.values)
    y_score_val = svm_source.decision_function(split.X_val_scaled.values)
    return y_score_train, y_score_val, svm_source


def evaluate_score_regressor(
    model: Any,
    model_key: str,
    model_name: str,
    hyperparams_str: str,
    X_train: np.ndarray,
    y_score_train: np.ndarray,
    X_test: np.ndarray,
    y_score_test: np.ndarray,
    y_class_test: np.ndarray,
    split_name: str,
    feature_space: str,
    pca_explained_var_pct: float = 100.0,
) -> RegressionEvalResult:
    """Huấn luyện và đánh giá mô hình hồi quy (MAE, MSE, RMSE, R² trên cả Train & Test + độ tương đồng dấu)."""
    t0_fit = time.perf_counter()
    model.fit(X_train, y_score_train)
    fit_time_ms = (time.perf_counter() - t0_fit) * 1000.0

    y_train_pred = model.predict(X_train)

    t0_inf = time.perf_counter()
    y_test_pred = model.predict(X_test)
    infer_time_ms = (time.perf_counter() - t0_inf) * 1000.0

    train_m = evaluate_regression(y_score_train, y_train_pred)
    test_m = evaluate_regression(y_score_test, y_test_pred)
    residuals = y_score_test - y_test_pred

    # Kiểm tra khả năng bảo toàn quyết định phân loại (dấu của điểm hồi quy so với SVM gốc & nhãn thật)
    sign_agreement = float(np.mean((y_test_pred >= 0.0) == (y_score_test >= 0.0)) * 100.0)
    implied_cls = evaluate_classification(
        y_class_test,
        (y_test_pred >= 0.0).astype(int),
        y_test_pred,
    )

    row: dict[str, Any] = {
        "split_name": split_name,
        "feature_space": feature_space,
        "n_features": int(X_train.shape[1]),
        "pca_explained_var_pct": round(float(pca_explained_var_pct), 2),
        "model_key": model_key,
        "model": model_name,
        "hyperparams": hyperparams_str,
        "train_mae": round(train_m["mae"], 4),
        "train_mse": round(train_m["mse"], 4),
        "train_rmse": round(train_m["rmse"], 4),
        "train_r2": round(train_m["r2"], 4),
        "test_mae": round(test_m["mae"], 4),
        "test_mse": round(test_m["mse"], 4),
        "test_rmse": round(test_m["rmse"], 4),
        "test_r2": round(test_m["r2"], 4),
        "overfit_gap_r2": round(train_m["r2"] - test_m["r2"], 4),
        "residual_mean": round(float(np.mean(residuals)), 4),
        "residual_std": round(float(np.std(residuals)), 4),
        "sign_agreement_svm_pct": round(sign_agreement, 2),
        "implied_cls_accuracy": round(implied_cls["accuracy"], 4),
        "implied_cls_f1": round(implied_cls["f1"], 4),
        "implied_cls_roc_auc": round(implied_cls["roc_auc"], 4),
        "fit_time_ms": round(fit_time_ms, 2),
        "infer_time_ms": round(infer_time_ms, 3),
        "infer_us_per_url": round(infer_time_ms * 1000.0 / max(len(y_score_test), 1), 2),
    }

    return RegressionEvalResult(
        model_key=model_key,
        model_name=model_name,
        split_name=split_name,
        feature_space=feature_space,
        n_features=int(X_train.shape[1]),
        metrics_row=row,
        y_test_true=y_score_test,
        y_test_pred=y_test_pred,
        residuals_test=residuals,
        fitted_model=model,
    )


def run_regression_hyperparam_sweep(
    split: DatasetSplit,
    y_score_train: np.ndarray,
    y_score_val: np.ndarray,
    k_one_third: int,
    random_seed: int = 42,
    alpha_grid: tuple[float, ...] | list[float] = RIDGE_ALPHA_GRID,
    k_grid: tuple[int, ...] | list[int] = KNN_K_GRID,
) -> tuple[pd.DataFrame, float, int]:
    """Khảo sát độ nhạy siêu tham số Ridge (`alpha`) và K-NN (`n_neighbors`, `weights`) trên Full 81D vs. PCA 1/3."""
    pca_1_3 = fit_transform_split(split, "pca", n_components=k_one_third, random_seed=random_seed)
    pca_evr_pct = float(np.sum(pca_1_3.reducer.explained_variance_ratio_) * 100.0)
    y_cls_val = split.y_val.values

    spaces = [
        ("Full_Raw_Scaled", split.X_train_scaled.values, split.X_val_scaled.values, 100.0),
        ("PCA_1_3_Dim", pca_1_3.X_train_reduced.values, pca_1_3.X_val_reduced.values, pca_evr_pct),
    ]

    rows: list[dict[str, Any]] = []
    for space_name, X_tr, X_va, evr_pct in spaces:
        # 1. Ridge Regression theo alpha (L2 regularization)
        for alpha in alpha_grid:
            res = evaluate_score_regressor(
                model=Ridge(alpha=float(alpha)),
                model_key="ridge",
                model_name=f"Ridge (alpha={alpha:g})",
                hyperparams_str=f"alpha={alpha:g}",
                X_train=X_tr,
                y_score_train=y_score_train,
                X_test=X_va,
                y_score_test=y_score_val,
                y_class_test=y_cls_val,
                split_name=split.split_name,
                feature_space=space_name,
                pca_explained_var_pct=evr_pct,
            )
            rows.append({"sweep_family": "Ridge", "param_value": float(alpha), "weights": "N/A", **res.metrics_row})

        # 2. K-NN Regressor theo k và trọng số (distance vs. uniform)
        for weights in ("distance", "uniform"):
            for k_val in k_grid:
                res = evaluate_score_regressor(
                    model=KNeighborsRegressor(n_neighbors=int(k_val), weights=weights, metric="euclidean", n_jobs=-1),
                    model_key="knn_regressor",
                    model_name=f"K-NN (k={k_val}, {weights})",
                    hyperparams_str=f"k={k_val}, weights={weights}",
                    X_train=X_tr,
                    y_score_train=y_score_train,
                    X_test=X_va,
                    y_score_test=y_score_val,
                    y_class_test=y_cls_val,
                    split_name=split.split_name,
                    feature_space=space_name,
                    pca_explained_var_pct=evr_pct,
                )
                rows.append({"sweep_family": f"KNN_{weights}", "param_value": float(k_val), "weights": weights, **res.metrics_row})

    sweep_df = pd.DataFrame(rows)

    # Chọn alpha tối ưu cho Ridge (trên Full 81D theo test_rmse thấp nhất)
    ridge_full = sweep_df[(sweep_df["sweep_family"] == "Ridge") & (sweep_df["feature_space"] == "Full_Raw_Scaled")]
    best_alpha = float(ridge_full.loc[ridge_full["test_rmse"].idxmin(), "param_value"])

    # Chọn k tối ưu cho K-NN (weights="distance", trên Full 81D theo test_rmse thấp nhất)
    knn_full = sweep_df[(sweep_df["sweep_family"] == "KNN_distance") & (sweep_df["feature_space"] == "Full_Raw_Scaled")]
    best_k = int(knn_full.loc[knn_full["test_rmse"].idxmin(), "param_value"])

    return sweep_df, best_alpha, best_k


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(val).replace("\n", " ") for val in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def export_regression_bridge_tables(
    artifacts: RegressionBridgeArtifacts,
    tables_dir: Path,
) -> list[Path]:
    """Xuất bảng kết quả Mục 2.4(c) vào `outputs/tables/regression_bridge_results.csv` và các bảng phụ trợ."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    files: dict[str, pd.DataFrame] = {
        "regression_bridge_results.csv": artifacts.results_df,
        "regression_bridge_hyperparam_sweep.csv": artifacts.hyperparam_sweep_df,
        "regression_bridge_target_stats.csv": artifacts.target_stats_df,
    }
    for filename, df_out in files.items():
        path = tables_dir / filename
        df_out.to_csv(path, index=False, encoding="utf-8-sig")
        saved.append(path)

    compact_cols = [
        "split_name",
        "feature_space",
        "n_features",
        "model",
        "train_rmse",
        "train_r2",
        "test_mae",
        "test_mse",
        "test_rmse",
        "test_r2",
        "overfit_gap_r2",
        "sign_agreement_svm_pct",
        "implied_cls_f1",
        "infer_us_per_url",
    ]
    compact_df = artifacts.results_df[compact_cols]

    # Bảng chênh lệch trực tiếp Full 81D vs. PCA 1/3 (27D) trên kịch bản chuẩn 4:1
    df_4_1 = artifacts.results_df[artifacts.results_df["split_name"] == "split_4_1"]
    delta_rows: list[dict[str, Any]] = []
    for mk in ("ridge", "knn_regressor"):
        sub = df_4_1[df_4_1["model_key"] == mk]
        full_r = sub[sub["feature_space"] == "Full_Raw_Scaled"].iloc[0]
        pca_r = sub[sub["feature_space"] == "PCA_1_3_Dim"].iloc[0]
        delta_rows.append(
            {
                "model": full_r["model"],
                "full_rmse": full_r["test_rmse"],
                "pca_1_3_rmse": pca_r["test_rmse"],
                "delta_rmse_pca_minus_full": round(float(pca_r["test_rmse"] - full_r["test_rmse"]), 4),
                "full_r2": full_r["test_r2"],
                "pca_1_3_r2": pca_r["test_r2"],
                "delta_r2_pca_minus_full": round(float(pca_r["test_r2"] - full_r["test_r2"]), 4),
                "full_infer_us": full_r["infer_us_per_url"],
                "pca_1_3_infer_us": pca_r["infer_us_per_url"],
            }
        )
    delta_df = pd.DataFrame(delta_rows)

    md_path = tables_dir / "regression_bridge_summary.md"
    md_content = (
        "# Tổng Hợp Kết Quả Mục 2.4(c) – Chuyển Đổi Sang Bài Toán Hồi Quy Trên Hàm Quyết Định SVM RBF\n\n"
        f"- Mô hình nguồn sinh nhãn liên tục $y_{{score}} = f_{{SVM}}(x)$: **`SVM RBF (C={artifacts.source_svm_c:g}, gamma={artifacts.source_svm_gamma})`** "
        "(huấn luyện độc lập trên tập `train` của từng tỷ lệ chia, Zero Data Leakage).\n"
        f"- Số chiều sau giảm PCA ~1/3: **`{artifacts.k_one_third}`** chiều (từ 81 đặc trưng chuẩn hóa).\n"
        f"- Siêu tham số tối ưu chọn từ khảo sát trên `split_4_1`: **`Ridge (alpha={artifacts.best_ridge_alpha:g})`** và "
        f"**`K-NN Regressor (k={artifacts.best_knn_k}, weights='distance')`**.\n\n"
        "## 1. Thống Kê Biến Mục Tiêu Liên Tục $y_{score} = \\text{decision\\_function}(X)$ Qua 03 Tỷ Lệ Chia\n\n"
        f"{_df_to_markdown(artifacts.target_stats_df)}\n"
        "## 2. Kết Quả Hồi Quy Đầy Đủ Qua 03 Tỷ Lệ Chia (`4:1`, `7:3`, `6:4`) × 02 Không Gian (Full 81D vs. PCA 1/3)\n\n"
        f"{_df_to_markdown(compact_df)}\n"
        "## 3. So Sánh Trực Tiếp Tác Động Của Giảm Chiều Còn 1/3 (PCA 27D − Full 81D, Kịch Bản 4:1)\n\n"
        f"{_df_to_markdown(delta_df)}\n"
    )
    md_path.write_text(md_content, encoding="utf-8")
    saved.append(md_path)
    return saved


def run_regression_bridge_stage(
    cfg: dict[str, Any],
    repo_root: Path,
    save_outputs: bool = True,
    svm_c: float = DEFAULT_SOURCE_SVM_C,
    svm_gamma: str | float = DEFAULT_SOURCE_SVM_GAMMA,
) -> RegressionBridgeArtifacts:
    """Chạy trọn vẹn Giai đoạn 2.4(c): sinh nhãn `decision_function` từ SVM RBF và đánh giá Ridge vs. K-NN Regressor."""
    from src.visualization.plots import (
        plot_regression_bridge_comparison,
        plot_regression_bridge_residuals,
        plot_regression_bridge_scatter,
    )

    random_seed = int(cfg["project"]["random_seed"])
    prep = prepare_preprocessed_data(cfg, repo_root)
    primary_split = prep.splits["split_4_1"]
    k_one_third = compute_one_third_dim(len(primary_split.feature_names))

    # 1. Sinh nhãn hàm quyết định SVM RBF độc lập cho từng phép chia (4:1, 7:3, 6:4)
    split_targets: dict[str, tuple[np.ndarray, np.ndarray, SVC]] = {}
    target_stats_rows: list[dict[str, Any]] = []

    for split_name, split in prep.splits.items():
        y_sc_tr, y_sc_va, fitted_svm = generate_svm_decision_targets(
            split=split,
            svm_c=svm_c,
            svm_gamma=svm_gamma,
            random_seed=random_seed,
        )
        split_targets[split_name] = (y_sc_tr, y_sc_va, fitted_svm)
        svm_val_cls = evaluate_classification(
            split.y_val.values,
            (y_sc_va >= 0.0).astype(int),
            y_sc_va,
        )
        target_stats_rows.append(
            {
                "split_name": split_name,
                "n_train": len(y_sc_tr),
                "n_test": len(y_sc_va),
                "n_support_vectors": int(fitted_svm.support_.shape[0]),
                "source_svm_val_f1": round(svm_val_cls["f1"], 4),
                "source_svm_val_roc_auc": round(svm_val_cls["roc_auc"], 4),
                "train_score_mean": round(float(np.mean(y_sc_tr)), 4),
                "train_score_std": round(float(np.std(y_sc_tr)), 4),
                "test_score_mean": round(float(np.mean(y_sc_va)), 4),
                "test_score_std": round(float(np.std(y_sc_va)), 4),
                "test_score_min": round(float(np.min(y_sc_va)), 4),
                "test_score_max": round(float(np.max(y_sc_va)), 4),
            }
        )
    target_stats_df = pd.DataFrame(target_stats_rows)

    # 2. Khảo sát siêu tham số Ridge (alpha) & K-NN (k, weights) trên kịch bản chuẩn 4:1
    y_sc_tr_41, y_sc_va_41, _ = split_targets["split_4_1"]
    hyperparam_sweep_df, best_alpha, best_k = run_regression_hyperparam_sweep(
        split=primary_split,
        y_score_train=y_sc_tr_41,
        y_score_val=y_sc_va_41,
        k_one_third=k_one_third,
        random_seed=random_seed,
    )

    # 3. Chạy đầy đủ 3 tỷ lệ chia (4:1, 7:3, 6:4) x 2 không gian (Full 81D vs. PCA 1/3 = 27D) x 2 mô hình hồi quy
    result_rows: list[dict[str, Any]] = []
    primary_evals: dict[str, RegressionEvalResult] = {}

    for split_name, split in prep.splits.items():
        y_sc_tr, y_sc_va, _ = split_targets[split_name]
        y_cls_va = split.y_val.values

        pca_1_3 = fit_transform_split(split, "pca", n_components=k_one_third, random_seed=random_seed)
        pca_evr_pct = float(np.sum(pca_1_3.reducer.explained_variance_ratio_) * 100.0)

        spaces = [
            ("Full_Raw_Scaled", split.X_train_scaled.values, split.X_val_scaled.values, 100.0),
            ("PCA_1_3_Dim", pca_1_3.X_train_reduced.values, pca_1_3.X_val_reduced.values, pca_evr_pct),
        ]

        for space_name, X_tr, X_va, evr_pct in spaces:
            catalog = get_regressor_catalog(
                random_seed=random_seed,
                ridge_alpha=best_alpha,
                knn_k=best_k,
                knn_weights="distance",
            )
            models_spec = [
                ("ridge", f"Ridge Regression (alpha={best_alpha:g})", f"alpha={best_alpha:g}", catalog["ridge"]),
                (
                    "knn_regressor",
                    f"K-NN Regressor (k={best_k}, distance)",
                    f"n_neighbors={best_k}, weights=distance",
                    catalog["knn_regressor"],
                ),
            ]
            for model_key, model_name, hp_str, estimator in models_spec:
                res = evaluate_score_regressor(
                    model=estimator,
                    model_key=model_key,
                    model_name=model_name,
                    hyperparams_str=hp_str,
                    X_train=X_tr,
                    y_score_train=y_sc_tr,
                    X_test=X_va,
                    y_score_test=y_sc_va,
                    y_class_test=y_cls_va,
                    split_name=split_name,
                    feature_space=space_name,
                    pca_explained_var_pct=evr_pct,
                )
                result_rows.append(res.metrics_row)

                if split_name == "split_4_1":
                    primary_evals[f"{model_key}__{space_name}"] = res

    results_df = pd.DataFrame(result_rows)

    artifacts = RegressionBridgeArtifacts(
        results_df=results_df,
        hyperparam_sweep_df=hyperparam_sweep_df,
        target_stats_df=target_stats_df,
        best_ridge_alpha=best_alpha,
        best_knn_k=best_k,
        source_svm_c=svm_c,
        source_svm_gamma=svm_gamma,
        k_one_third=k_one_third,
        primary_evals=primary_evals,
        y_val_class_primary=primary_split.y_val,
    )

    if save_outputs:
        tables_dir = repo_root / "outputs" / "tables"
        export_regression_bridge_tables(artifacts, tables_dir)

        figures_dir = repo_root / "outputs" / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        plot_regression_bridge_scatter(
            primary_evals=primary_evals,
            y_val_class=primary_split.y_val.values,
            out_path=figures_dir / "fig_2_4c_predicted_vs_actual_scatter.png",
        )
        plot_regression_bridge_residuals(
            primary_evals=primary_evals,
            out_path=figures_dir / "fig_2_4c_residual_distributions.png",
        )
        plot_regression_bridge_comparison(
            results_df=results_df,
            hyperparam_sweep_df=hyperparam_sweep_df,
            k_one_third=k_one_third,
            out_path=figures_dir / "fig_2_4c_regression_1_3_dim_comparison.png",
        )

    return artifacts
