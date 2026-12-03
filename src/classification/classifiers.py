"""Module phân loại có giám sát (Mục 2.4a, 2.4b) – Phương án 3: 04 mô hình phủ đủ 3 nhóm.

Hiện triển khai hoàn chỉnh:
- Nhóm 1 (Thành viên 1):
  + Gaussian Naïve Bayes (Mô hình Sinh - Generative, tinh chỉnh `var_smoothing`)
  + Decision Tree (Phi tuyến, chẩn đoán Overfitting & cắt tỉa `max_depth`, `min_samples_leaf`, `ccp_alpha`)
- Nhóm 2 (Thành viên 2):
  + Logistic Regression (Mô hình Phân biệt Tuyến tính, hiệu chỉnh `L2`/`L1` theo `C`,
    độ thưa đặc trưng, phân tích trọng số w_j, độ nhạy `length_url` và phân tích lỗi FP/FN)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

from src.data.preprocess import (
    DatasetSplit,
    get_active_feature_groups,
    get_feature_group,
    prepare_preprocessed_data,
)
from src.evaluation.metrics import evaluate_classification
from src.features.dimensionality_reduction import compute_one_third_dim, fit_transform_split


@dataclass
class ModelEvalResult:
    """Kết quả đánh giá đầy đủ (Train & Validation + độ trễ) của một mô hình phân loại."""

    model_name: str
    split_name: str
    feature_space: str
    n_features: int
    metrics_row: dict[str, Any]
    y_val_pred: np.ndarray
    y_val_score: np.ndarray
    conf_matrix: np.ndarray
    fitted_model: Any


@dataclass
class Group1ClassificationArtifacts:
    """Tổng hợp toàn bộ kết quả thực nghiệm Phân loại Nhóm 1 (Mục 2.4a, 2.4b)."""

    all_scenarios_df: pd.DataFrame
    dt_depth_sweep_df: pd.DataFrame
    dt_pruning_compare_df: pd.DataFrame
    gnb_smoothing_sweep_df: pd.DataFrame
    best_var_smoothing: float
    feature_importance_df: pd.DataFrame
    decision_rules_text: str
    primary_evals: dict[str, ModelEvalResult]
    y_val_primary: pd.Series


def get_classifier_catalog(random_seed: int = 42) -> dict[str, object]:
    """Danh mục 04 mô hình phân loại chủ lực đã chốt theo Phương án 3:
    - Nhóm 1: Gaussian Naïve Bayes (Sinh - Generative), Decision Tree (Phi tuyến, dễ giải thích & cắt tỉa)
    - Nhóm 2: Logistic Regression (Phân biệt Tuyến tính, hiệu chỉnh L2/L1, tốc độ cao cho trình duyệt)
    - Nhóm 3: SVM Kernel RBF (Phân biệt Phi tuyến lề cực đại, độ chính xác cao cho tường lửa)
    """
    return {
        "gaussian_nb": GaussianNB(var_smoothing=1e-8),
        "decision_tree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=5,
            ccp_alpha=0.001,
            random_state=random_seed,
        ),
        "logistic_regression": LogisticRegression(C=1.0, max_iter=1000, random_state=random_seed),
        "svm_rbf": SVC(kernel="rbf", C=1.0, gamma="scale", probability=False, random_state=random_seed),
    }


def _get_positive_scores(model: Any, X: np.ndarray) -> np.ndarray:
    """Lấy điểm xác suất/margin cho lớp dương (phishing=1) để tính ROC-AUC."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X).astype(float)


def evaluate_binary_classifier(
    model: Any,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    split_name: str,
    feature_space: str,
) -> ModelEvalResult:
    """Huấn luyện và đánh giá mô hình trên cả tập Train và Validation kèm độ trễ suy luận."""
    t0_fit = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time_ms = (time.perf_counter() - t0_fit) * 1000.0

    y_train_pred = model.predict(X_train)
    y_train_score = _get_positive_scores(model, X_train)

    t0_inf = time.perf_counter()
    y_val_pred = model.predict(X_val)
    infer_time_ms = (time.perf_counter() - t0_inf) * 1000.0
    y_val_score = _get_positive_scores(model, X_val)

    train_m = evaluate_classification(y_train, y_train_pred, y_train_score)
    val_m = evaluate_classification(y_val, y_val_pred, y_val_score)

    cm = confusion_matrix(y_val, y_val_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    val_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    val_fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    row: dict[str, Any] = {
        "split_name": split_name,
        "feature_space": feature_space,
        "n_features": int(X_train.shape[1]),
        "model": model_name,
        "train_accuracy": round(train_m["accuracy"], 4),
        "train_precision": round(train_m["precision"], 4),
        "train_recall": round(train_m["recall"], 4),
        "train_f1": round(train_m["f1"], 4),
        "train_roc_auc": round(train_m["roc_auc"], 4),
        "val_accuracy": round(val_m["accuracy"], 4),
        "val_precision": round(val_m["precision"], 4),
        "val_recall": round(val_m["recall"], 4),
        "val_f1": round(val_m["f1"], 4),
        "val_roc_auc": round(val_m["roc_auc"], 4),
        "overfit_gap_acc": round(train_m["accuracy"] - val_m["accuracy"], 4),
        "overfit_gap_f1": round(train_m["f1"] - val_m["f1"], 4),
        "val_fpr": round(val_fpr, 4),
        "val_fnr": round(val_fnr, 4),
        "fit_time_ms": round(fit_time_ms, 2),
        "infer_time_ms": round(infer_time_ms, 3),
        "infer_us_per_url": round(infer_time_ms * 1000.0 / max(len(y_val), 1), 2),
    }

    if isinstance(model, DecisionTreeClassifier):
        row["tree_depth"] = int(model.get_depth())
        row["tree_leaves"] = int(model.get_n_leaves())
    else:
        row["tree_depth"] = np.nan
        row["tree_leaves"] = np.nan

    return ModelEvalResult(
        model_name=model_name,
        split_name=split_name,
        feature_space=feature_space,
        n_features=int(X_train.shape[1]),
        metrics_row=row,
        y_val_pred=y_val_pred,
        y_val_score=y_val_score,
        conf_matrix=cm,
        fitted_model=model,
    )


def run_gnb_smoothing_sweep(
    split: DatasetSplit,
    smoothing_grid: list[float] | None = None,
) -> tuple[pd.DataFrame, float]:
    """Khảo sát siêu tham số `var_smoothing` cho GaussianNB trên tập chuẩn hóa."""
    grid = smoothing_grid or [1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 5e-2, 1e-1, 3e-1, 1.0]
    X_tr = split.X_train_scaled.values
    y_tr = split.y_train.values
    X_va = split.X_val_scaled.values
    y_va = split.y_val.values

    rows: list[dict[str, Any]] = []
    for vs in grid:
        res = evaluate_binary_classifier(
            model=GaussianNB(var_smoothing=vs),
            model_name=f"GaussianNB(vs={vs:.0e})",
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            split_name=split.split_name,
            feature_space="Full_Raw_Scaled",
        )
        row = {"var_smoothing": vs, **res.metrics_row}
        rows.append(row)

    df = pd.DataFrame(rows)
    best_idx = int(df["val_f1"].idxmax())
    best_vs = float(df.loc[best_idx, "var_smoothing"])
    return df, best_vs


def run_dt_overfitting_and_pruning_study(
    split: DatasetSplit,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Khảo sát hiện tượng Overfitting theo `max_depth` và đối chứng các mức cắt tỉa (Pruning)."""
    X_tr = split.X_train_scaled.values
    y_tr = split.y_train.values
    X_va = split.X_val_scaled.values
    y_va = split.y_val.values

    # 1. Quét theo max_depth (không giới hạn lá & ccp_alpha=0) để vẽ đường cong Train vs. Val
    depth_candidates: list[int | None] = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]
    depth_rows: list[dict[str, Any]] = []
    for d in depth_candidates:
        label = "None (Unpruned)" if d is None else str(d)
        res = evaluate_binary_classifier(
            model=DecisionTreeClassifier(max_depth=d, min_samples_leaf=1, ccp_alpha=0.0, random_state=random_seed),
            model_name=f"DT_depth_{label}",
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            split_name=split.split_name,
            feature_space="Full_Raw_Scaled",
        )
        depth_rows.append({"max_depth_setting": label, **res.metrics_row})
    depth_df = pd.DataFrame(depth_rows)

    # 2. So sánh các cấu hình cắt tỉa (Regularization) cụ thể
    pruning_configs = [
        ("Unpruned (Overfit)", {"max_depth": None, "min_samples_leaf": 1, "ccp_alpha": 0.0}),
        ("Pre-pruned (max_depth=10)", {"max_depth": 10, "min_samples_leaf": 1, "ccp_alpha": 0.0}),
        ("Pre-pruned (depth=10, leaf=5)", {"max_depth": 10, "min_samples_leaf": 5, "ccp_alpha": 0.0}),
        ("Pre + Post Pruned (depth=10, leaf=5, ccp=0.001)", {"max_depth": 10, "min_samples_leaf": 5, "ccp_alpha": 0.001}),
        ("Strong Pruned (depth=8, leaf=10, ccp=0.002)", {"max_depth": 8, "min_samples_leaf": 10, "ccp_alpha": 0.002}),
    ]
    prune_rows: list[dict[str, Any]] = []
    for cfg_name, params in pruning_configs:
        res = evaluate_binary_classifier(
            model=DecisionTreeClassifier(random_state=random_seed, **params),
            model_name=cfg_name,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            split_name=split.split_name,
            feature_space="Full_Raw_Scaled",
        )
        prune_rows.append(
            {
                "config_label": cfg_name,
                "max_depth_param": str(params["max_depth"]),
                "min_samples_leaf": params["min_samples_leaf"],
                "ccp_alpha": params["ccp_alpha"],
                **res.metrics_row,
            }
        )
    pruning_df = pd.DataFrame(prune_rows)
    return depth_df, pruning_df


def _build_feature_spaces_for_split(
    split: DatasetSplit,
    variance_threshold: float,
    random_seed: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Tạo 04 không gian đặc trưng chuẩn không rò rỉ dữ liệu cho một phép chia."""
    url_cols = get_active_feature_groups(split.feature_names)["URL"]
    pca_90 = fit_transform_split(split, "pca", n_components=variance_threshold, random_seed=random_seed)
    k_1_3 = compute_one_third_dim(len(split.feature_names))
    fa_1_3 = fit_transform_split(split, "factor_analysis", n_components=k_1_3, random_seed=random_seed)

    return {
        "Full_Raw_Scaled": (split.X_train_scaled.values, split.X_val_scaled.values),
        "URL_Only_Scaled": (split.X_train_scaled[url_cols].values, split.X_val_scaled[url_cols].values),
        "PCA_90pct": (pca_90.X_train_reduced.values, pca_90.X_val_reduced.values),
        "FactorAnalysis_1_3": (fa_1_3.X_train_reduced.values, fa_1_3.X_val_reduced.values),
    }


def extract_dt_interpretability(
    dt_pruned: DecisionTreeClassifier,
    split: DatasetSplit,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, str]:
    """Rút trích bảng Feature Importance (Gini) và luật cây quyết định ngắn gọn dễ diễn giải."""
    importances = dt_pruned.feature_importances_
    fi_df = pd.DataFrame(
        {
            "feature": split.feature_names,
            "group": [get_feature_group(c) for c in split.feature_names],
            "gini_importance": importances,
        }
    )
    fi_df = fi_df.sort_values("gini_importance", ascending=False).reset_index(drop=True)
    fi_df["gini_importance"] = fi_df["gini_importance"].round(5)
    fi_df["importance_pct"] = (fi_df["gini_importance"] * 100.0).round(2)

    # Huấn luyện cây nông (max_depth=3) trên dữ liệu gốc (chưa scale) để xuất luật dễ đọc cho con người
    shallow_tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=random_seed)
    shallow_tree.fit(split.X_train_raw.values, split.y_train.values)
    rules_text = export_text(
        shallow_tree,
        feature_names=split.feature_names,
        class_names=["legitimate(0)", "phishing(1)"],
        decimals=2,
    )
    return fi_df, rules_text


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


def export_group1_tables(
    artifacts: Group1ClassificationArtifacts,
    tables_dir: Path,
) -> list[Path]:
    """Xuất toàn bộ bảng kết quả Phân loại Nhóm 1 ra CSV và Markdown vào `outputs/tables/`."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    files: dict[str, pd.DataFrame] = {
        "table_2_4_group1_all_scenarios.csv": artifacts.all_scenarios_df,
        "table_2_4_group1_dt_depth_sweep.csv": artifacts.dt_depth_sweep_df,
        "table_2_4_group1_dt_pruning_compare.csv": artifacts.dt_pruning_compare_df,
        "table_2_4_group1_gnb_smoothing_sweep.csv": artifacts.gnb_smoothing_sweep_df,
        "table_2_4_group1_feature_importance.csv": artifacts.feature_importance_df,
    }
    for filename, df_out in files.items():
        path = tables_dir / filename
        df_out.to_csv(path, index=False, encoding="utf-8-sig")
        saved.append(path)

    rules_path = tables_dir / "table_2_4_group1_decision_rules.txt"
    rules_path.write_text(artifacts.decision_rules_text, encoding="utf-8")
    saved.append(rules_path)

    # Bản tóm tắt Markdown gọn đẹp cho Báo cáo Chương 4.3
    split_4_1_df = artifacts.all_scenarios_df[artifacts.all_scenarios_df["split_name"] == "split_4_1"][
        [
            "feature_space",
            "n_features",
            "model",
            "train_f1",
            "val_f1",
            "overfit_gap_f1",
            "val_accuracy",
            "val_recall",
            "val_fpr",
            "val_roc_auc",
            "infer_us_per_url",
        ]
    ]
    prune_compact = artifacts.dt_pruning_compare_df[
        [
            "config_label",
            "tree_depth",
            "tree_leaves",
            "train_accuracy",
            "val_accuracy",
            "train_f1",
            "val_f1",
            "overfit_gap_f1",
            "val_roc_auc",
        ]
    ]
    top15_fi = artifacts.feature_importance_df.head(15)

    md_path = tables_dir / "table_2_4_group1_summary.md"
    md_content = (
        "# Tổng Hợp Kết Quả Phân Loại Nhóm 1 – Gaussian Naïve Bayes & Decision Tree (Mục 2.4a, 2.4b)\n\n"
        f"- `var_smoothing` tối ưu cho GaussianNB (theo Val F1 trên `split_4_1`): **{artifacts.best_var_smoothing:.0e}**.\n\n"
        "## 1. So Sánh Các Không Gian Đặc Trưng Trên Kịch Bản Chuẩn 4:1 (80% – 20%)\n\n"
        f"{_df_to_markdown(split_4_1_df)}\n"
        "## 2. Chẩn Đoán Overfitting & Hiệu Quả Cắt Tỉa Decision Tree (Full Features – 4:1)\n\n"
        f"{_df_to_markdown(prune_compact)}\n"
        "## 3. Top 15 Đặc Trưng Quan Trọng Nhất (Gini Importance – Decision Tree Đã Cắt Tỉa)\n\n"
        f"{_df_to_markdown(top15_fi)}\n"
        "## 4. Luật Cây Quyết Định Ngắn Gọn (max_depth=3, Thang Đo Gốc)\n\n"
        "```text\n"
        f"{artifacts.decision_rules_text}"
        "```\n"
    )
    md_path.write_text(md_content, encoding="utf-8")
    saved.append(md_path)
    return saved


def run_group1_classification_stage(
    cfg: dict[str, Any],
    repo_root: Path,
    save_outputs: bool = True,
) -> Group1ClassificationArtifacts:
    """Chạy trọn vẹn thực nghiệm Phân loại Nhóm 1 (Mục 2.4a, 2.4b) trên 3 tỷ lệ chia & 4 không gian đặc trưng."""
    from src.visualization.plots import (
        plot_group1_confusion_matrices,
        plot_group1_feature_importance,
        plot_group1_overfitting_regularization,
        plot_group1_roc_curves,
    )

    random_seed = int(cfg["project"]["random_seed"])
    variance_threshold = float(cfg["dimensionality_reduction"].get("variance_threshold", 0.90))

    prep = prepare_preprocessed_data(cfg, repo_root)
    primary_split = prep.splits["split_4_1"]

    # 1. Khảo sát Regularization trên kịch bản chuẩn 4:1
    gnb_sweep_df, best_vs = run_gnb_smoothing_sweep(primary_split)
    dt_depth_df, dt_pruning_df = run_dt_overfitting_and_pruning_study(primary_split, random_seed=random_seed)

    # 2. Chạy đầy đủ 3 tỷ lệ chia (4:1, 7:3, 6:4) x 4 không gian đặc trưng x 4 cấu hình Nhóm 1
    all_rows: list[dict[str, Any]] = []
    primary_evals: dict[str, ModelEvalResult] = {}

    for split_name, split in prep.splits.items():
        spaces = _build_feature_spaces_for_split(split, variance_threshold, random_seed)
        y_tr = split.y_train.values
        y_va = split.y_val.values

        for space_name, (X_tr, X_va) in spaces.items():
            models_spec = [
                ("GaussianNB (Default, vs=1e-9)", GaussianNB(var_smoothing=1e-9)),
                (f"GaussianNB (Tuned, vs={best_vs:.0e})", GaussianNB(var_smoothing=best_vs)),
                (
                    "DecisionTree (Unpruned)",
                    DecisionTreeClassifier(max_depth=None, min_samples_leaf=1, ccp_alpha=0.0, random_state=random_seed),
                ),
                (
                    "DecisionTree (Pruned)",
                    DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, ccp_alpha=0.001, random_state=random_seed),
                ),
            ]
            for model_name, estimator in models_spec:
                res = evaluate_binary_classifier(
                    model=estimator,
                    model_name=model_name,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_val=X_va,
                    y_val=y_va,
                    split_name=split_name,
                    feature_space=space_name,
                )
                all_rows.append(res.metrics_row)

                if split_name == "split_4_1":
                    if space_name == "Full_Raw_Scaled":
                        primary_evals[model_name] = res
                    elif space_name == "URL_Only_Scaled" and model_name == "DecisionTree (Pruned)":
                        primary_evals["DecisionTree (Pruned – URL-Only)"] = res
                    elif space_name == "PCA_90pct" and model_name == "DecisionTree (Pruned)":
                        primary_evals["DecisionTree (Pruned – PCA 90%)"] = res

    all_scenarios_df = pd.DataFrame(all_rows)

    # 3. Feature Importance & Luật cây quyết định ngắn gọn
    dt_pruned_model = primary_evals["DecisionTree (Pruned)"].fitted_model
    fi_df, rules_text = extract_dt_interpretability(dt_pruned_model, primary_split, random_seed=random_seed)

    artifacts = Group1ClassificationArtifacts(
        all_scenarios_df=all_scenarios_df,
        dt_depth_sweep_df=dt_depth_df,
        dt_pruning_compare_df=dt_pruning_df,
        gnb_smoothing_sweep_df=gnb_sweep_df,
        best_var_smoothing=best_vs,
        feature_importance_df=fi_df,
        decision_rules_text=rules_text,
        primary_evals=primary_evals,
        y_val_primary=primary_split.y_val,
    )

    if save_outputs:
        tables_dir = repo_root / "outputs" / "tables"
        export_group1_tables(artifacts, tables_dir)

        figures_dir = repo_root / "outputs" / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        gnb_tuned_key = f"GaussianNB (Tuned, vs={best_vs:.0e})"
        cm_targets = [
            primary_evals[gnb_tuned_key],
            primary_evals["DecisionTree (Unpruned)"],
            primary_evals["DecisionTree (Pruned)"],
        ]
        plot_group1_confusion_matrices(
            eval_results=cm_targets,
            out_path=figures_dir / "fig_2_4_group1_confusion_matrices.png",
        )

        roc_curves_data: list[tuple[str, np.ndarray, np.ndarray, float]] = []
        y_val_arr = primary_split.y_val.values
        for label_key in [
            "GaussianNB (Default, vs=1e-9)",
            gnb_tuned_key,
            "DecisionTree (Unpruned)",
            "DecisionTree (Pruned)",
            "DecisionTree (Pruned – URL-Only)",
            "DecisionTree (Pruned – PCA 90%)",
        ]:
            ev = primary_evals[label_key]
            fpr, tpr, _ = roc_curve(y_val_arr, ev.y_val_score)
            roc_curves_data.append((label_key, fpr, tpr, ev.metrics_row["val_roc_auc"]))

        plot_group1_roc_curves(
            roc_curves_data=roc_curves_data,
            out_path=figures_dir / "fig_2_4_group1_roc_curves.png",
        )
        plot_group1_overfitting_regularization(
            dt_depth_df=dt_depth_df,
            dt_pruned_row=primary_evals["DecisionTree (Pruned)"].metrics_row,
            gnb_smoothing_df=gnb_sweep_df,
            best_vs=best_vs,
            out_path=figures_dir / "fig_2_4_group1_overfitting_regularization.png",
        )
        plot_group1_feature_importance(
            fi_df=fi_df,
            out_path=figures_dir / "fig_2_4_group1_feature_importance.png",
            top_n=15,
        )

    return artifacts


# ---------------------------------------------------------------------------
# Phân loại Nhóm 2 (Thành viên 2): Logistic Regression (Tuyến tính phân biệt)
# ---------------------------------------------------------------------------

LENGTH_URL_BINS: tuple[tuple[str, float, float], ...] = (
    ("<=35", -np.inf, 35.0),
    ("36-50", 35.0, 50.0),
    ("51-75", 50.0, 75.0),
    ("76-120", 75.0, 120.0),
    (">120", 120.0, np.inf),
)


@dataclass
class Group2LogRegArtifacts:
    """Tổng hợp toàn bộ kết quả thực nghiệm Phân loại Nhóm 2 – Logistic Regression (Mục 2.4a, 2.4b)."""

    all_scenarios_df: pd.DataFrame
    reg_sweep_df: pd.DataFrame
    best_c_l2: float
    best_c_l1: float
    compact_c_l1: float
    length_sensitivity_df: pd.DataFrame
    coefficients_df: pd.DataFrame
    error_profile_df: pd.DataFrame
    error_cases_df: pd.DataFrame
    primary_evals: dict[str, ModelEvalResult]
    y_val_primary: pd.Series


def build_logistic_regression(
    penalty: str = "l2",
    C: float = 1.0,
    random_seed: int = 42,
    max_iter: int = 2000,
) -> LogisticRegression:
    """Khởi tạo Logistic Regression với solver tối ưu cho từng chuẩn phạt L2 (`lbfgs`) và L1 (`liblinear`)."""
    pen = penalty.lower()
    if pen == "l2":
        return LogisticRegression(
            penalty="l2",
            C=float(C),
            solver="lbfgs",
            max_iter=max_iter,
            random_state=random_seed,
        )
    if pen == "l1":
        return LogisticRegression(
            penalty="l1",
            C=float(C),
            solver="liblinear",
            max_iter=max_iter,
            random_state=random_seed,
        )
    raise ValueError(f"Penalty không hỗ trợ: {penalty}. Chọn 'l2' hoặc 'l1'.")


def _fit_eval_logreg(
    penalty: str,
    C: float,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    split_name: str,
    feature_space: str,
    random_seed: int = 42,
) -> ModelEvalResult:
    """Huấn luyện và đánh giá Logistic Regression (ẩn cảnh báo vô hại `iprint` của SciPy/sklearn 1.5)."""
    estimator = build_logistic_regression(penalty=penalty, C=C, random_seed=random_seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning)
        res = evaluate_binary_classifier(
            model=estimator,
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            split_name=split_name,
            feature_space=feature_space,
        )
    coef = res.fitted_model.coef_.ravel()
    n_total = len(coef)
    n_nonzero = int((np.abs(coef) > 1e-6).sum())
    n_zero = n_total - n_nonzero
    res.metrics_row["penalty"] = penalty.upper()
    res.metrics_row["C"] = float(C)
    res.metrics_row["n_nonzero_coefs"] = n_nonzero
    res.metrics_row["n_zero_coefs"] = n_zero
    res.metrics_row["sparsity_pct"] = round(n_zero / n_total * 100.0, 2) if n_total > 0 else 0.0
    res.metrics_row["weight_l2_norm"] = round(float(np.linalg.norm(coef, ord=2)), 4)
    res.metrics_row["weight_l1_norm"] = round(float(np.linalg.norm(coef, ord=1)), 4)
    res.metrics_row["val_pr_auc"] = round(float(average_precision_score(y_val, res.y_val_score)), 4)
    return res


def run_logreg_regularization_sweep(
    split: DatasetSplit,
    c_grid: list[float] | None = None,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, float, float]:
    """Khảo sát cả `L2` và `L1` penalty qua dải hệ số `C` để chẩn đoán Overfitting & Sparsity."""
    grid = c_grid or [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    X_tr = split.X_train_scaled.values
    y_tr = split.y_train.values
    X_va = split.X_val_scaled.values
    y_va = split.y_val.values

    rows: list[dict[str, Any]] = []
    for penalty in ("l2", "l1"):
        for c_val in grid:
            res = _fit_eval_logreg(
                penalty=penalty,
                C=c_val,
                model_name=f"LogReg ({penalty.upper()}, C={c_val:g})",
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_va,
                split_name=split.split_name,
                feature_space="Full_Raw_Scaled",
                random_seed=random_seed,
            )
            rows.append(res.metrics_row)

    df = pd.DataFrame(rows)
    l2_df = df[df["penalty"] == "L2"]
    l1_df = df[df["penalty"] == "L1"]
    best_c_l2 = float(l2_df.loc[l2_df["val_f1"].idxmax(), "C"])
    best_c_l1 = float(l1_df.loc[l1_df["val_f1"].idxmax(), "C"])
    return df, best_c_l2, best_c_l1


def analyze_logreg_length_sensitivity(
    split: DatasetSplit,
    eval_full: ModelEvalResult,
    eval_url_only: ModelEvalResult,
) -> pd.DataFrame:
    """Đánh giá độ ổn định của Logistic Regression theo từng khoảng độ dài URL (`length_url`)."""
    lengths = split.X_val_raw["length_url"].values
    y_val = split.y_val.values

    rows: list[dict[str, Any]] = []
    for model_label, ev in [
        ("LogReg L2 – Full (81D)", eval_full),
        ("LogReg L2 – URL-Only (55D)", eval_url_only),
    ]:
        for bin_label, lo, hi in LENGTH_URL_BINS:
            mask = (lengths > lo) & (lengths <= hi)
            n_bin = int(mask.sum())
            if n_bin == 0:
                continue
            y_b = y_val[mask]
            pred_b = ev.y_val_pred[mask]
            score_b = ev.y_val_score[mask]
            has_both = len(np.unique(y_b)) >= 2
            m = evaluate_classification(y_b, pred_b, score_b if has_both else None)
            cm = confusion_matrix(y_b, pred_b, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan
            fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else np.nan

            rows.append(
                {
                    "model_space": model_label,
                    "length_bin": bin_label,
                    "n_samples": n_bin,
                    "phishing_pct": round(float(y_b.mean() * 100.0), 2),
                    "accuracy": round(m["accuracy"], 4),
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "f1": round(m["f1"], 4),
                    "roc_auc": round(m["roc_auc"], 4) if "roc_auc" in m else np.nan,
                    "fpr": round(fpr, 4) if pd.notna(fpr) else np.nan,
                    "fnr": round(fnr, 4) if pd.notna(fnr) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def extract_logreg_coefficients(
    model_l2: LogisticRegression,
    model_l1_tuned: LogisticRegression,
    model_l1_compact: LogisticRegression,
    feature_names: list[str],
) -> pd.DataFrame:
    """Trích xuất bảng hệ số trọng số w_j của L2 & L1 trên thang chuẩn hóa (giải thích tính minh bạch)."""
    w_l2 = model_l2.coef_.ravel()
    w_l1 = model_l1_tuned.coef_.ravel()
    w_l1_c = model_l1_compact.coef_.ravel()

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "group": [get_feature_group(c) for c in feature_names],
            "coef_l2": np.round(w_l2, 5),
            "abs_coef_l2": np.round(np.abs(w_l2), 5),
            "odds_ratio_l2": np.round(np.exp(np.clip(w_l2, -20.0, 20.0)), 4),
            "coef_l1_tuned": np.round(w_l1, 5),
            "coef_l1_compact": np.round(w_l1_c, 5),
            "kept_by_l1_compact": np.abs(w_l1_c) > 1e-6,
            "direction": ["Phishing (+)" if v >= 0 else "Legitimate (-)" for v in w_l2],
        }
    )
    return df.sort_values("abs_coef_l2", ascending=False).reset_index(drop=True)


def analyze_logreg_errors(
    split: DatasetSplit,
    eval_result: ModelEvalResult,
    top_n_each: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Phân tích hồ sơ lỗi False Positive (chặn nhầm web sạch) và False Negative (bỏ lọt phishing)."""
    y_true = split.y_val.values
    y_pred = eval_result.y_val_pred
    y_prob = eval_result.y_val_score
    X_raw = split.X_val_raw.reset_index(drop=True)
    X_scaled = split.X_val_scaled.reset_index(drop=True)
    urls = split.url_val.reset_index(drop=True) if split.url_val is not None else pd.Series([""] * len(y_true))
    weights = eval_result.fitted_model.coef_.ravel()
    feat_names = split.feature_names

    categories = {
        "TN (Legit đúng)": (y_true == 0) & (y_pred == 0),
        "FP (Chặn nhầm web sạch)": (y_true == 0) & (y_pred == 1),
        "FN (Bỏ lọt phishing)": (y_true == 1) & (y_pred == 0),
        "TP (Phishing đúng)": (y_true == 1) & (y_pred == 1),
    }

    profile_rows: list[dict[str, Any]] = []
    n_total = len(y_true)
    for cat_name, mask in categories.items():
        n_c = int(mask.sum())
        row: dict[str, Any] = {
            "outcome": cat_name,
            "count": n_c,
            "pct_of_val": round(n_c / n_total * 100.0, 2) if n_total > 0 else 0.0,
            "mean_prob_phish": round(float(y_prob[mask].mean()), 4) if n_c > 0 else np.nan,
            "median_prob_phish": round(float(np.median(y_prob[mask])), 4) if n_c > 0 else np.nan,
        }
        for col in ("length_url", "page_rank", "google_index", "nb_hyperlinks", "domain_age", "phish_hints", "ratio_digits_url"):
            if col in X_raw.columns and n_c > 0:
                row[f"mean_{col}"] = round(float(X_raw.loc[mask, col].mean()), 3)
            else:
                row[f"mean_{col}"] = np.nan
        profile_rows.append(row)
    error_profile_df = pd.DataFrame(profile_rows)

    def _explain_row(idx: int, want_positive: bool) -> str:
        contrib = weights * X_scaled.iloc[idx].values
        order = np.argsort(contrib)[::-1] if want_positive else np.argsort(contrib)
        top_items = [f"{feat_names[j]} ({contrib[j]:+.2f})" for j in order[:3]]
        return ", ".join(top_items)

    case_rows: list[dict[str, Any]] = []
    # Top FP: web sạch nhưng mô hình dự đoán xác suất Phishing cao nhất
    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    fp_ranked = fp_idx[np.argsort(y_prob[fp_idx])[::-1][:top_n_each]]
    for idx in fp_ranked:
        raw_url = str(urls.iloc[idx])
        case_rows.append(
            {
                "error_type": "FP (Chặn nhầm web sạch)",
                "url_preview": raw_url if len(raw_url) <= 65 else raw_url[:62] + "...",
                "pred_prob_phish": round(float(y_prob[idx]), 4),
                "length_url": int(X_raw["length_url"].iloc[idx]) if "length_url" in X_raw.columns else np.nan,
                "page_rank": int(X_raw["page_rank"].iloc[idx]) if "page_rank" in X_raw.columns else np.nan,
                "google_index": int(X_raw["google_index"].iloc[idx]) if "google_index" in X_raw.columns else np.nan,
                "nb_hyperlinks": int(X_raw["nb_hyperlinks"].iloc[idx]) if "nb_hyperlinks" in X_raw.columns else np.nan,
                "domain_age": int(X_raw["domain_age"].iloc[idx]) if "domain_age" in X_raw.columns else np.nan,
                "top_misleading_contributions": _explain_row(int(idx), want_positive=True),
            }
        )

    # Top FN: web lừa đảo nhưng mô hình dự đoán xác suất Phishing thấp nhất
    fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]
    fn_ranked = fn_idx[np.argsort(y_prob[fn_idx])[:top_n_each]]
    for idx in fn_ranked:
        raw_url = str(urls.iloc[idx])
        case_rows.append(
            {
                "error_type": "FN (Bỏ lọt web lừa đảo)",
                "url_preview": raw_url if len(raw_url) <= 65 else raw_url[:62] + "...",
                "pred_prob_phish": round(float(y_prob[idx]), 4),
                "length_url": int(X_raw["length_url"].iloc[idx]) if "length_url" in X_raw.columns else np.nan,
                "page_rank": int(X_raw["page_rank"].iloc[idx]) if "page_rank" in X_raw.columns else np.nan,
                "google_index": int(X_raw["google_index"].iloc[idx]) if "google_index" in X_raw.columns else np.nan,
                "nb_hyperlinks": int(X_raw["nb_hyperlinks"].iloc[idx]) if "nb_hyperlinks" in X_raw.columns else np.nan,
                "domain_age": int(X_raw["domain_age"].iloc[idx]) if "domain_age" in X_raw.columns else np.nan,
                "top_misleading_contributions": _explain_row(int(idx), want_positive=False),
            }
        )

    error_cases_df = pd.DataFrame(case_rows)
    return error_profile_df, error_cases_df


def export_group2_logreg_tables(
    artifacts: Group2LogRegArtifacts,
    tables_dir: Path,
) -> list[Path]:
    """Xuất toàn bộ bảng kết quả Phân loại Nhóm 2 (Logistic Regression) với tiền tố tách biệt cho Thành viên 2."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    files: dict[str, pd.DataFrame] = {
        "classification_member2_logreg_all_scenarios.csv": artifacts.all_scenarios_df,
        "classification_member2_logreg_reg_sweep.csv": artifacts.reg_sweep_df,
        "classification_member2_logreg_length_sensitivity.csv": artifacts.length_sensitivity_df,
        "classification_member2_logreg_coefficients.csv": artifacts.coefficients_df,
        "classification_member2_logreg_error_profile.csv": artifacts.error_profile_df,
        "classification_member2_logreg_error_cases.csv": artifacts.error_cases_df,
    }
    for filename, df_out in files.items():
        path = tables_dir / filename
        df_out.to_csv(path, index=False, encoding="utf-8-sig")
        saved.append(path)

    split_4_1_df = artifacts.all_scenarios_df[artifacts.all_scenarios_df["split_name"] == "split_4_1"][
        [
            "feature_space",
            "n_features",
            "model",
            "train_f1",
            "val_f1",
            "overfit_gap_f1",
            "val_accuracy",
            "val_precision",
            "val_recall",
            "val_fpr",
            "val_roc_auc",
            "val_pr_auc",
            "sparsity_pct",
            "fit_time_ms",
            "infer_us_per_url",
        ]
    ]
    reg_compact = artifacts.reg_sweep_df[
        [
            "penalty",
            "C",
            "train_f1",
            "val_f1",
            "overfit_gap_f1",
            "val_roc_auc",
            "val_fpr",
            "val_fnr",
            "n_nonzero_coefs",
            "sparsity_pct",
            "weight_l2_norm",
            "infer_us_per_url",
        ]
    ]
    top_pos = artifacts.coefficients_df.sort_values("coef_l2", ascending=False).head(10)[
        ["feature", "group", "coef_l2", "odds_ratio_l2", "coef_l1_compact", "kept_by_l1_compact"]
    ]
    top_neg = artifacts.coefficients_df.sort_values("coef_l2", ascending=True).head(10)[
        ["feature", "group", "coef_l2", "odds_ratio_l2", "coef_l1_compact", "kept_by_l1_compact"]
    ]

    md_path = tables_dir / "classification_member2_logreg_summary.md"
    md_content = (
        "# Tổng Hợp Kết Quả Phân Loại Nhóm 2 – Logistic Regression (Thành Viên 2 – Mục 2.4a, 2.4b)\n\n"
        f"- Hệ số hiệu chỉnh tối ưu trên `split_4_1` (Full 81D): **`L2: C = {artifacts.best_c_l2:g}`**, "
        f"**`L1: C = {artifacts.best_c_l1:g}`** (và cấu hình L1 thưa gọn **`C = {artifacts.compact_c_l1:g}`**).\n\n"
        "## 1. So Sánh Các Không Gian Đặc Trưng Trên Kịch Bản Chuẩn 4:1 (80% – 20%)\n\n"
        f"{_df_to_markdown(split_4_1_df)}\n"
        "## 2. Khảo Sát Regularization (L2 vs. L1) & Độ Thưa Đặc Trưng Theo Hệ Số C (Full 81D – 4:1)\n\n"
        f"{_df_to_markdown(reg_compact)}\n"
        "## 3. Phân Tích Độ Ổn Định Theo Khoảng Độ Dài URL (`length_url` – Tập Validation 4:1)\n\n"
        f"{_df_to_markdown(artifacts.length_sensitivity_df)}\n"
        "## 4. Top 10 Đặc Trưng Có Trọng Số Dương Lớn Nhất (Đẩy Mạnh Xác Suất Phishing)\n\n"
        f"{_df_to_markdown(top_pos)}\n"
        "## 5. Top 10 Đặc Trưng Có Trọng Số Âm Lớn Nhất (Đặc Trưng Của Trang Hợp Pháp)\n\n"
        f"{_df_to_markdown(top_neg)}\n"
        "## 6. Hồ Sơ Phân Tích Lỗi False Positive & False Negative (LogReg L2 Tuned – Full 81D – 4:1)\n\n"
        f"{_df_to_markdown(artifacts.error_profile_df)}\n"
    )
    md_path.write_text(md_content, encoding="utf-8")
    saved.append(md_path)
    return saved


def run_group2_logreg_stage(
    cfg: dict[str, Any],
    repo_root: Path,
    save_outputs: bool = True,
) -> Group2LogRegArtifacts:
    """Chạy trọn vẹn thực nghiệm Phân loại Nhóm 2 – Logistic Regression (Thành viên 2, Mục 2.4a, 2.4b)."""
    from src.visualization.plots import (
        plot_group2_logreg_coefficients,
        plot_group2_logreg_confusion_matrices,
        plot_group2_logreg_length_sensitivity,
        plot_group2_logreg_regularization,
        plot_group2_logreg_roc_pr_prob,
    )

    random_seed = int(cfg["project"]["random_seed"])
    variance_threshold = float(cfg["dimensionality_reduction"].get("variance_threshold", 0.90))
    c_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    compact_c_l1 = 0.1

    prep = prepare_preprocessed_data(cfg, repo_root)
    primary_split = prep.splits["split_4_1"]

    # 1. Khảo sát Regularization L2 vs. L1 theo C trên kịch bản chuẩn 4:1 (Full 81D)
    reg_sweep_df, best_c_l2, best_c_l1 = run_logreg_regularization_sweep(
        split=primary_split,
        c_grid=c_grid,
        random_seed=random_seed,
    )

    # 2. Chạy đầy đủ 3 tỷ lệ chia (4:1, 7:3, 6:4) x 4 không gian đặc trưng x 4 cấu hình Logistic Regression
    all_rows: list[dict[str, Any]] = []
    primary_evals: dict[str, ModelEvalResult] = {}

    for split_name, split in prep.splits.items():
        spaces = _build_feature_spaces_for_split(split, variance_threshold, random_seed)
        y_tr = split.y_train.values
        y_va = split.y_val.values

        for space_name, (X_tr, X_va) in spaces.items():
            models_spec = [
                ("LogReg (L2, C=100 – Weak Reg)", "l2", 100.0),
                (f"LogReg (L2, C={best_c_l2:g} – Tuned)", "l2", best_c_l2),
                (f"LogReg (L1, C={best_c_l1:g} – Tuned)", "l1", best_c_l1),
                (f"LogReg (L1, C={compact_c_l1:g} – Compact Sparse)", "l1", compact_c_l1),
            ]
            for model_name, pen, c_val in models_spec:
                res = _fit_eval_logreg(
                    penalty=pen,
                    C=c_val,
                    model_name=model_name,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_val=X_va,
                    y_val=y_va,
                    split_name=split_name,
                    feature_space=space_name,
                    random_seed=random_seed,
                )
                all_rows.append(res.metrics_row)

                if split_name == "split_4_1":
                    if space_name == "Full_Raw_Scaled":
                        primary_evals[model_name] = res
                    elif model_name == f"LogReg (L2, C={best_c_l2:g} – Tuned)":
                        if space_name == "URL_Only_Scaled":
                            primary_evals["LogReg (L2 Tuned – URL-Only)"] = res
                        elif space_name == "PCA_90pct":
                            primary_evals["LogReg (L2 Tuned – PCA 90%)"] = res
                        elif space_name == "FactorAnalysis_1_3":
                            primary_evals["LogReg (L2 Tuned – FA 1/3)"] = res

    all_scenarios_df = pd.DataFrame(all_rows)

    key_l2_tuned = f"LogReg (L2, C={best_c_l2:g} – Tuned)"
    key_l1_tuned = f"LogReg (L1, C={best_c_l1:g} – Tuned)"
    key_l1_compact = f"LogReg (L1, C={compact_c_l1:g} – Compact Sparse)"

    eval_full_l2 = primary_evals[key_l2_tuned]
    eval_url_l2 = primary_evals["LogReg (L2 Tuned – URL-Only)"]

    # 3. Độ nhạy theo khoảng độ dài URL (`length_url`)
    length_sensitivity_df = analyze_logreg_length_sensitivity(
        split=primary_split,
        eval_full=eval_full_l2,
        eval_url_only=eval_url_l2,
    )

    # 4. Giải thích hệ số trọng số w_j (L2 & L1)
    coefficients_df = extract_logreg_coefficients(
        model_l2=eval_full_l2.fitted_model,
        model_l1_tuned=primary_evals[key_l1_tuned].fitted_model,
        model_l1_compact=primary_evals[key_l1_compact].fitted_model,
        feature_names=primary_split.feature_names,
    )

    # 5. Phân tích chi tiết lỗi False Positive & False Negative
    error_profile_df, error_cases_df = analyze_logreg_errors(
        split=primary_split,
        eval_result=eval_full_l2,
        top_n_each=8,
    )

    artifacts = Group2LogRegArtifacts(
        all_scenarios_df=all_scenarios_df,
        reg_sweep_df=reg_sweep_df,
        best_c_l2=best_c_l2,
        best_c_l1=best_c_l1,
        compact_c_l1=compact_c_l1,
        length_sensitivity_df=length_sensitivity_df,
        coefficients_df=coefficients_df,
        error_profile_df=error_profile_df,
        error_cases_df=error_cases_df,
        primary_evals=primary_evals,
        y_val_primary=primary_split.y_val,
    )

    if save_outputs:
        tables_dir = repo_root / "outputs" / "tables"
        export_group2_logreg_tables(artifacts, tables_dir)

        figures_dir = repo_root / "outputs" / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        cm_targets = [
            eval_full_l2,
            primary_evals[key_l1_compact],
            primary_evals["LogReg (L2 Tuned – PCA 90%)"],
            eval_url_l2,
        ]
        plot_group2_logreg_confusion_matrices(
            eval_results=cm_targets,
            out_path=figures_dir / "fig_2_4_group2_logreg_confusion_matrices.png",
        )

        y_val_arr = primary_split.y_val.values
        roc_data: list[tuple[str, np.ndarray, np.ndarray, float]] = []
        pr_data: list[tuple[str, np.ndarray, np.ndarray, float]] = []
        curve_keys = [
            (key_l2_tuned, "Full 81D – L2 Tuned"),
            (key_l1_compact, f"Full 81D – L1 Sparse (C={compact_c_l1:g})"),
            ("LogReg (L2 Tuned – PCA 90%)", "PCA 90% (52D) – L2"),
            ("LogReg (L2 Tuned – FA 1/3)", "Factor Analysis (27D) – L2"),
            ("LogReg (L2 Tuned – URL-Only)", "URL-Only (55D) – L2"),
        ]
        for key_name, short_label in curve_keys:
            ev = primary_evals[key_name]
            fpr, tpr, _ = roc_curve(y_val_arr, ev.y_val_score)
            prec, rec, _ = precision_recall_curve(y_val_arr, ev.y_val_score)
            roc_data.append((short_label, fpr, tpr, ev.metrics_row["val_roc_auc"]))
            pr_data.append((short_label, rec, prec, ev.metrics_row["val_pr_auc"]))

        plot_group2_logreg_roc_pr_prob(
            roc_data=roc_data,
            pr_data=pr_data,
            y_true=y_val_arr,
            y_prob_primary=eval_full_l2.y_val_score,
            out_path=figures_dir / "fig_2_4_group2_logreg_roc_pr_prob.png",
        )
        plot_group2_logreg_regularization(
            reg_sweep_df=reg_sweep_df,
            best_c_l2=best_c_l2,
            compact_c_l1=compact_c_l1,
            out_path=figures_dir / "fig_2_4_group2_logreg_regularization.png",
        )
        plot_group2_logreg_coefficients(
            coefficients_df=coefficients_df,
            top_n_each=12,
            out_path=figures_dir / "fig_2_4_group2_logreg_coefficients.png",
        )
        plot_group2_logreg_length_sensitivity(
            length_sensitivity_df=length_sensitivity_df,
            error_profile_df=error_profile_df,
            out_path=figures_dir / "fig_2_4_group2_logreg_length_sensitivity.png",
        )

    return artifacts
