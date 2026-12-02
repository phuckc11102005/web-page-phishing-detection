"""Module phân loại có giám sát (Mục 2.4a, 2.4b) – Phương án 3: 04 mô hình phủ đủ 3 nhóm.

Hiện triển khai hoàn chỉnh Nhóm 1 (Thành viên 1):
- Gaussian Naïve Bayes (Mô hình Sinh - Generative, tinh chỉnh `var_smoothing`)
- Decision Tree (Phi tuyến, chẩn đoán Overfitting & cắt tỉa `max_depth`, `min_samples_leaf`, `ccp_alpha`)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve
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
