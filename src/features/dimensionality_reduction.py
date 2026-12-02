"""Module giảm chiều dữ liệu (Mục 2.2 & Mục 2.4c): PCA, Factor Analysis và t-SNE (2D).

Mọi bộ biến đổi (PCA, Factor Analysis) tuân thủ tuyệt đối quy tắc Zero Data Leakage:
chỉ `fit` trên tập `X_train_scaled` sau đó `transform` lên `X_val_scaled`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.manifold import TSNE
from sklearn.metrics import mean_squared_error, silhouette_score

from src.data.preprocess import DatasetSplit, prepare_preprocessed_data


@dataclass
class ReducedSplit:
    """Kết quả giảm chiều không rò rỉ cho một phép chia train/validation."""

    method: str
    n_components: int
    X_train_reduced: pd.DataFrame
    X_val_reduced: pd.DataFrame
    reducer: PCA | FactorAnalysis
    fit_time_sec: float
    train_recon_mse: float
    val_recon_mse: float


@dataclass
class DimRedArtifacts:
    """Tổng hợp toàn bộ kết quả thực nghiệm Mục 2.2 (PCA, Factor Analysis, t-SNE 2D)."""

    split_name: str
    n_features_input: int
    k_one_third: int
    k_90_variance: int
    k_95_variance: int
    n_components_pairwise: int
    pca_full: PCA
    pca_pairwise_split: ReducedSplit
    pca_one_third_split: ReducedSplit
    pca_90_split: ReducedSplit
    fa_pairwise_split: ReducedSplit
    fa_one_third_split: ReducedSplit
    tsne_val_2d: pd.DataFrame
    tsne_time_sec: float
    y_val: pd.Series
    variance_milestones_df: pd.DataFrame
    pca_stats_df: pd.DataFrame
    fa_stats_df: pd.DataFrame
    comparison_df: pd.DataFrame


def compute_one_third_dim(n_features: int) -> int:
    """Tính số chiều xấp xỉ 1/3 số chiều ban đầu theo yêu cầu Mục 2.4(c)."""
    return max(1, round(n_features / 3))


def build_reducer(method: str, n_components: int | float | None, random_seed: int = 42):
    """Khởi tạo mô hình giảm chiều dữ liệu đã chốt theo Phương án 3."""
    method_key = method.lower()
    if method_key == "pca":
        return PCA(n_components=n_components, random_state=random_seed)
    if method_key == "factor_analysis":
        if n_components is None or isinstance(n_components, float):
            raise ValueError("FactorAnalysis yêu cầu n_components là số nguyên dương.")
        return FactorAnalysis(n_components=int(n_components), random_state=random_seed)
    if method_key == "tsne":
        return TSNE(
            n_components=2,
            perplexity=30.0,
            init="pca",
            learning_rate="auto",
            random_state=random_seed,
        )
    raise ValueError(f"Phương pháp giảm chiều chưa hỗ trợ: {method}")


def _reconstruct_from_reducer(
    reducer: PCA | FactorAnalysis,
    Z: np.ndarray,
) -> np.ndarray:
    """Tái tạo lại dữ liệu gốc từ không gian giảm chiều để tính sai số tái tạo (MSE)."""
    if isinstance(reducer, PCA):
        return reducer.inverse_transform(Z)
    if isinstance(reducer, FactorAnalysis):
        return Z @ reducer.components_ + reducer.mean_
    raise TypeError(f"Không hỗ trợ tái tạo cho kiểu: {type(reducer)}")


def fit_transform_split(
    split: DatasetSplit,
    method: str,
    n_components: int | float,
    random_seed: int = 42,
) -> ReducedSplit:
    """Fit bộ giảm chiều (PCA hoặc Factor Analysis) CHỈ trên tập train và transform lên train/val."""
    method_key = method.lower()
    if method_key not in ("pca", "factor_analysis"):
        raise ValueError("fit_transform_split chỉ hỗ trợ 'pca' hoặc 'factor_analysis'.")

    reducer = build_reducer(method_key, n_components=n_components, random_seed=random_seed)

    t0 = time.perf_counter()
    Z_train = reducer.fit_transform(split.X_train_scaled.values)
    fit_time_sec = time.perf_counter() - t0
    Z_val = reducer.transform(split.X_val_scaled.values)

    k = int(Z_train.shape[1])
    prefix = "PC" if method_key == "pca" else "FA"
    col_names = [f"{prefix}{i}" for i in range(1, k + 1)]

    X_train_red = pd.DataFrame(Z_train, columns=col_names, index=split.X_train_scaled.index)
    X_val_red = pd.DataFrame(Z_val, columns=col_names, index=split.X_val_scaled.index)

    X_train_hat = _reconstruct_from_reducer(reducer, Z_train)
    X_val_hat = _reconstruct_from_reducer(reducer, Z_val)
    train_mse = float(mean_squared_error(split.X_train_scaled.values, X_train_hat))
    val_mse = float(mean_squared_error(split.X_val_scaled.values, X_val_hat))

    return ReducedSplit(
        method=method_key,
        n_components=k,
        X_train_reduced=X_train_red,
        X_val_reduced=X_val_red,
        reducer=reducer,
        fit_time_sec=fit_time_sec,
        train_recon_mse=train_mse,
        val_recon_mse=val_mse,
    )


def _top_loading_features(
    loading_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 3,
) -> str:
    """Trả về chuỗi Top K đặc trưng gốc có hệ số tải tuyệt đối lớn nhất trên một thành phần."""
    order = np.argsort(np.abs(loading_row))[::-1][:top_k]
    return ", ".join(f"{feature_names[idx]} ({loading_row[idx]:+.2f})" for idx in order)


def compute_pca_variance_milestones(
    pca_full: PCA,
    n_features_input: int,
    variance_threshold: float = 0.90,
) -> tuple[pd.DataFrame, int, int, int]:
    """Tính phương sai giải thích và phương sai tích lũy của PCA tại các mốc số chiều quan trọng."""
    evr = pca_full.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    k_one_third = compute_one_third_dim(n_features_input)
    k_90 = int(np.searchsorted(cum_evr, variance_threshold) + 1)
    k_95 = int(np.searchsorted(cum_evr, 0.95) + 1)

    candidate_dims = [
        (2, "Trực quan hóa 2D (PC1–PC2)"),
        (4, "4 thành phần chính đầu tiên"),
        (6, "6 thành phần chính đầu tiên (Pairplot)"),
        (10, "10 thành phần chính đầu tiên"),
        (20, "20 thành phần chính đầu tiên"),
        (k_one_third, f"Giảm còn 1/3 số chiều sau làm sạch ({n_features_input}/3)"),
        (29, "Mốc 29 chiều (~1/3 của 87 đặc trưng gốc)"),
        (k_90, f"Ngưỡng bảo tồn >= {int(variance_threshold * 100)}% phương sai (Mục 2.4a)"),
        (k_95, "Ngưỡng bảo tồn >= 95% phương sai"),
        (n_features_input, "Toàn bộ không gian đặc trưng sạch"),
    ]

    # Khử trùng mốc nếu có 2 nhãn cùng rơi vào một số chiều
    seen: dict[int, str] = {}
    for k, note in candidate_dims:
        if 1 <= k <= n_features_input:
            if k in seen:
                seen[k] = f"{seen[k]}; {note}"
            else:
                seen[k] = note

    rows: list[dict[str, Any]] = []
    for k in sorted(seen.keys()):
        rows.append(
            {
                "n_components": k,
                "dim_reduction_pct": round((1.0 - k / n_features_input) * 100.0, 2),
                "component_k_evr_pct": round(float(evr[k - 1] * 100.0), 3),
                "cumulative_evr_pct": round(float(cum_evr[k - 1] * 100.0), 2),
                "milestone_note": seen[k],
            }
        )
    return pd.DataFrame(rows), k_one_third, k_90, k_95


def compute_component_stats(
    Z_train: pd.DataFrame,
    y_train: pd.Series,
    components_matrix: np.ndarray,
    feature_names: list[str],
    explained_ratio: np.ndarray | None = None,
    max_components: int = 10,
) -> pd.DataFrame:
    """Tính tham số thống kê (mean, std, min, quartiles, max, skewness), tương quan nhãn và top loadings."""
    cols = list(Z_train.columns[:max_components])
    records: list[dict[str, Any]] = []

    cum_var = 0.0
    for idx, col in enumerate(cols):
        s = Z_train[col]
        q25, median, q75 = s.quantile([0.25, 0.50, 0.75]).values
        corr_y = float(s.corr(y_train))

        row: dict[str, Any] = {
            "component": col,
            "mean": round(float(s.mean()), 6),
            "std": round(float(s.std(ddof=1)), 4),
            "min": round(float(s.min()), 4),
            "q25": round(float(q25), 4),
            "median": round(float(median), 4),
            "q75": round(float(q75), 4),
            "max": round(float(s.max()), 4),
            "skewness": round(float(s.skew()), 4),
            "corr_with_status": round(corr_y, 4),
            "abs_corr_with_status": round(abs(corr_y), 4),
        }
        if explained_ratio is not None and idx < len(explained_ratio):
            evr_pct = float(explained_ratio[idx] * 100.0)
            cum_var += evr_pct
            row["explained_var_pct"] = round(evr_pct, 3)
            row["cumulative_var_pct"] = round(cum_var, 3)

        row["top_contributing_features"] = _top_loading_features(
            components_matrix[idx], feature_names, top_k=3
        )
        records.append(row)

    return pd.DataFrame(records)


def _fa_explained_variance_ratios(fa: FactorAnalysis, X_train_scaled: np.ndarray) -> np.ndarray:
    """Tính tỷ lệ phương sai chung (common variance ratio) mà mỗi nhân tố ẩn giải thích."""
    total_var = float(np.sum(np.var(X_train_scaled, axis=0, ddof=0)))
    factor_vars = np.sum(fa.components_ ** 2, axis=1)
    if total_var <= 0:
        return np.zeros_like(factor_vars)
    return factor_vars / total_var


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Chuyển DataFrame sang bảng Markdown sạch mà không phụ thuộc gói `tabulate`."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(val).replace("\n", " ") for val in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def export_dimred_tables(artifacts: DimRedArtifacts, tables_dir: Path) -> list[Path]:
    """Xuất toàn bộ bảng thống kê & so sánh Mục 2.2 vào `outputs/tables/`."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    files: dict[str, pd.DataFrame] = {
        "table_2_2_pca_variance_milestones.csv": artifacts.variance_milestones_df,
        "table_2_2_pca_component_stats.csv": artifacts.pca_stats_df,
        "table_2_2_fa_component_stats.csv": artifacts.fa_stats_df,
        "table_2_2_pca_vs_fa_comparison.csv": artifacts.comparison_df,
    }
    for filename, df_out in files.items():
        path = tables_dir / filename
        df_out.to_csv(path, index=False, encoding="utf-8-sig")
        saved.append(path)

    md_path = tables_dir / "table_2_2_dimred_summary.md"
    pca_compact = artifacts.pca_stats_df[
        ["component", "std", "skewness", "explained_var_pct", "cumulative_var_pct", "corr_with_status", "top_contributing_features"]
    ]
    fa_compact = artifacts.fa_stats_df[
        ["component", "std", "skewness", "explained_var_pct", "cumulative_var_pct", "corr_with_status", "top_contributing_features"]
    ]
    md_content = (
        "# Tổng Hợp Kết Quả Giảm Chiều & Trực Quan Hóa Dữ Liệu (Mục 2.2)\n\n"
        f"- Phép chia tham chiếu (Zero Data Leakage): `{artifacts.split_name}` "
        f"(chỉ `fit` trên tập `train`, `transform` lên `val`).\n"
        f"- Số chiều đầu vào sau làm sạch: **{artifacts.n_features_input}** đặc trưng.\n"
        f"- Mốc giảm còn 1/3 số chiều: **{artifacts.k_one_third}** chiều.\n"
        f"- Mốc bảo tồn $\\ge 90\\%$ phương sai (PCA): **{artifacts.k_90_variance}** chiều.\n"
        f"- Mốc bảo tồn $\\ge 95\\%$ phương sai (PCA): **{artifacts.k_95_variance}** chiều.\n\n"
        "## 1. Phương Sai Giải Thích Của PCA Theo Các Mốc Số Chiều\n\n"
        f"{_df_to_markdown(artifacts.variance_milestones_df)}\n"
        "## 2. So Sánh Định Lượng PCA vs. Factor Analysis (và t-SNE 2D)\n\n"
        f"{_df_to_markdown(artifacts.comparison_df)}\n"
        "## 3. Thống Kê & Tương Quan Nhãn Của 10 Thành Phần Chính Đầu Tiên (PCA)\n\n"
        f"{_df_to_markdown(pca_compact)}\n"
        "## 4. Thống Kê & Tương Quan Nhãn Của 10 Nhân Tố Ẩn Đầu Tiên (Factor Analysis)\n\n"
        f"{_df_to_markdown(fa_compact)}\n"
    )
    md_path.write_text(md_content, encoding="utf-8")
    saved.append(md_path)
    return saved


def run_dimred_stage(
    cfg: dict[str, Any],
    repo_root: Path,
    save_outputs: bool = True,
) -> DimRedArtifacts:
    """Chạy trọn vẹn Giai đoạn 2.2: PCA, Factor Analysis, t-SNE 2D, xuất bảng & biểu đồ 300 DPI."""
    from src.visualization.plots import (
        plot_dimred_2d_comparison,
        plot_pca_explained_variance,
        plot_pca_pairplot,
    )

    random_seed = int(cfg["project"]["random_seed"])
    dim_cfg = cfg["dimensionality_reduction"]
    n_pairwise = int(dim_cfg.get("n_components_pairwise", 6))
    variance_threshold = float(dim_cfg.get("variance_threshold", 0.90))

    prep = prepare_preprocessed_data(cfg, repo_root)
    primary_split_name = "split_4_1" if "split_4_1" in prep.splits else next(iter(prep.splits))
    split = prep.splits[primary_split_name]
    n_features = len(split.feature_names)

    # 1. PCA toàn phần (fit CHỈ trên X_train_scaled) để phân tích phổ phương sai giải thích
    pca_full = PCA(n_components=None, random_state=random_seed)
    pca_full.fit(split.X_train_scaled.values)

    variance_milestones_df, k_one_third, k_90, k_95 = compute_pca_variance_milestones(
        pca_full=pca_full,
        n_features_input=n_features,
        variance_threshold=variance_threshold,
    )

    # 2. Fit các cấu hình PCA & Factor Analysis (Zero Leakage: chỉ fit trên train)
    pca_pairwise = fit_transform_split(split, "pca", n_components=n_pairwise, random_seed=random_seed)
    pca_one_third = fit_transform_split(split, "pca", n_components=k_one_third, random_seed=random_seed)
    pca_90 = fit_transform_split(split, "pca", n_components=k_90, random_seed=random_seed)

    fa_pairwise = fit_transform_split(split, "factor_analysis", n_components=n_pairwise, random_seed=random_seed)
    fa_one_third = fit_transform_split(split, "factor_analysis", n_components=k_one_third, random_seed=random_seed)

    # 3. Thống kê các thành phần chính PCA & nhân tố ẩn Factor Analysis (top 10)
    pca_top10 = fit_transform_split(split, "pca", n_components=min(10, n_features), random_seed=random_seed)
    fa_top10 = fit_transform_split(split, "factor_analysis", n_components=min(10, n_features), random_seed=random_seed)

    pca_stats_df = compute_component_stats(
        Z_train=pca_top10.X_train_reduced,
        y_train=split.y_train,
        components_matrix=pca_top10.reducer.components_,
        feature_names=split.feature_names,
        explained_ratio=pca_top10.reducer.explained_variance_ratio_,
        max_components=10,
    )
    fa_evr_top10 = _fa_explained_variance_ratios(fa_top10.reducer, split.X_train_scaled.values)
    fa_stats_df = compute_component_stats(
        Z_train=fa_top10.X_train_reduced,
        y_train=split.y_train,
        components_matrix=fa_top10.reducer.components_,
        feature_names=split.feature_names,
        explained_ratio=fa_evr_top10,
        max_components=10,
    )

    # 4. t-SNE 2D trên tập validation (2.286 mẫu chưa từng thấy) chỉ phục vụ trực quan hóa phi tuyến
    tsne = build_reducer("tsne", n_components=2, random_seed=random_seed)
    t0_tsne = time.perf_counter()
    Z_val_tsne = tsne.fit_transform(split.X_val_scaled.values)
    tsne_time_sec = time.perf_counter() - t0_tsne
    tsne_val_2d = pd.DataFrame(Z_val_tsne, columns=["tSNE1", "tSNE2"], index=split.X_val_scaled.index)

    # 5. Bảng so sánh định lượng PCA vs. Factor Analysis (và t-SNE 2D tham chiếu)
    pca_evr_6 = float(np.sum(pca_pairwise.reducer.explained_variance_ratio_) * 100.0)
    pca_evr_1_3 = float(np.sum(pca_one_third.reducer.explained_variance_ratio_) * 100.0)
    pca_evr_90 = float(np.sum(pca_90.reducer.explained_variance_ratio_) * 100.0)

    fa_evr_6 = float(np.sum(_fa_explained_variance_ratios(fa_pairwise.reducer, split.X_train_scaled.values)) * 100.0)
    fa_evr_1_3 = float(np.sum(_fa_explained_variance_ratios(fa_one_third.reducer, split.X_train_scaled.values)) * 100.0)

    y_val_arr = split.y_val.values
    sil_pca_2d = float(silhouette_score(pca_pairwise.X_val_reduced.iloc[:, :2].values, y_val_arr))
    sil_pca_6d = float(silhouette_score(pca_pairwise.X_val_reduced.values, y_val_arr))
    sil_pca_1_3 = float(silhouette_score(pca_one_third.X_val_reduced.values, y_val_arr))

    sil_fa_2d = float(silhouette_score(fa_pairwise.X_val_reduced.iloc[:, :2].values, y_val_arr))
    sil_fa_6d = float(silhouette_score(fa_pairwise.X_val_reduced.values, y_val_arr))
    sil_fa_1_3 = float(silhouette_score(fa_one_third.X_val_reduced.values, y_val_arr))

    sil_tsne_2d = float(silhouette_score(tsne_val_2d.values, y_val_arr))

    max_corr_pca_6 = float(pca_pairwise.X_train_reduced.corrwith(split.y_train).abs().max())
    max_corr_pca_1_3 = float(pca_one_third.X_train_reduced.corrwith(split.y_train).abs().max())
    max_corr_fa_6 = float(fa_pairwise.X_train_reduced.corrwith(split.y_train).abs().max())
    max_corr_fa_1_3 = float(fa_one_third.X_train_reduced.corrwith(split.y_train).abs().max())
    max_corr_tsne_2 = float(tsne_val_2d.corrwith(split.y_val).abs().max())

    comparison_rows = [
        {
            "method": "PCA",
            "n_components": n_pairwise,
            "scenario": f"Trực quan hóa {n_pairwise} thành phần đầu",
            "variance_explained_pct": round(pca_evr_6, 2),
            "train_recon_mse": round(pca_pairwise.train_recon_mse, 4),
            "val_recon_mse": round(pca_pairwise.val_recon_mse, 4),
            "max_abs_corr_status": round(max_corr_pca_6, 4),
            "val_class_silhouette_2d": round(sil_pca_2d, 4),
            "val_class_silhouette_full": round(sil_pca_6d, 4),
            "fit_time_sec": round(pca_pairwise.fit_time_sec, 3),
        },
        {
            "method": "Factor Analysis",
            "n_components": n_pairwise,
            "scenario": f"So sánh trực tiếp {n_pairwise} nhân tố ẩn",
            "variance_explained_pct": round(fa_evr_6, 2),
            "train_recon_mse": round(fa_pairwise.train_recon_mse, 4),
            "val_recon_mse": round(fa_pairwise.val_recon_mse, 4),
            "max_abs_corr_status": round(max_corr_fa_6, 4),
            "val_class_silhouette_2d": round(sil_fa_2d, 4),
            "val_class_silhouette_full": round(sil_fa_6d, 4),
            "fit_time_sec": round(fa_pairwise.fit_time_sec, 3),
        },
        {
            "method": "PCA",
            "n_components": k_one_third,
            "scenario": f"Giảm còn 1/3 chiều ({k_one_third} chiều)",
            "variance_explained_pct": round(pca_evr_1_3, 2),
            "train_recon_mse": round(pca_one_third.train_recon_mse, 4),
            "val_recon_mse": round(pca_one_third.val_recon_mse, 4),
            "max_abs_corr_status": round(max_corr_pca_1_3, 4),
            "val_class_silhouette_2d": round(sil_pca_2d, 4),
            "val_class_silhouette_full": round(sil_pca_1_3, 4),
            "fit_time_sec": round(pca_one_third.fit_time_sec, 3),
        },
        {
            "method": "Factor Analysis",
            "n_components": k_one_third,
            "scenario": f"Giảm còn 1/3 chiều ({k_one_third} nhân tố)",
            "variance_explained_pct": round(fa_evr_1_3, 2),
            "train_recon_mse": round(fa_one_third.train_recon_mse, 4),
            "val_recon_mse": round(fa_one_third.val_recon_mse, 4),
            "max_abs_corr_status": round(max_corr_fa_1_3, 4),
            "val_class_silhouette_2d": round(sil_fa_2d, 4),
            "val_class_silhouette_full": round(sil_fa_1_3, 4),
            "fit_time_sec": round(fa_one_third.fit_time_sec, 3),
        },
        {
            "method": "PCA",
            "n_components": k_90,
            "scenario": f"Bảo tồn >= {int(variance_threshold * 100)}% phương sai ({k_90} chiều)",
            "variance_explained_pct": round(pca_evr_90, 2),
            "train_recon_mse": round(pca_90.train_recon_mse, 4),
            "val_recon_mse": round(pca_90.val_recon_mse, 4),
            "max_abs_corr_status": round(float(pca_90.X_train_reduced.corrwith(split.y_train).abs().max()), 4),
            "val_class_silhouette_2d": round(sil_pca_2d, 4),
            "val_class_silhouette_full": round(float(silhouette_score(pca_90.X_val_reduced.values, y_val_arr)), 4),
            "fit_time_sec": round(pca_90.fit_time_sec, 3),
        },
        {
            "method": "t-SNE (2D Visual)",
            "n_components": 2,
            "scenario": "Trực quan hóa phi tuyến 2D (tập Validation)",
            "variance_explained_pct": np.nan,
            "train_recon_mse": np.nan,
            "val_recon_mse": np.nan,
            "max_abs_corr_status": round(max_corr_tsne_2, 4),
            "val_class_silhouette_2d": round(sil_tsne_2d, 4),
            "val_class_silhouette_full": round(sil_tsne_2d, 4),
            "fit_time_sec": round(tsne_time_sec, 3),
        },
    ]
    comparison_df = pd.DataFrame(comparison_rows)

    artifacts = DimRedArtifacts(
        split_name=primary_split_name,
        n_features_input=n_features,
        k_one_third=k_one_third,
        k_90_variance=k_90,
        k_95_variance=k_95,
        n_components_pairwise=n_pairwise,
        pca_full=pca_full,
        pca_pairwise_split=pca_pairwise,
        pca_one_third_split=pca_one_third,
        pca_90_split=pca_90,
        fa_pairwise_split=fa_pairwise,
        fa_one_third_split=fa_one_third,
        tsne_val_2d=tsne_val_2d,
        tsne_time_sec=tsne_time_sec,
        y_val=split.y_val,
        variance_milestones_df=variance_milestones_df,
        pca_stats_df=pca_stats_df,
        fa_stats_df=fa_stats_df,
        comparison_df=comparison_df,
    )

    if save_outputs:
        tables_dir = repo_root / "outputs" / "tables"
        export_dimred_tables(artifacts, tables_dir)

        figures_dir = repo_root / "outputs" / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        plot_pca_explained_variance(
            pca_full=pca_full,
            k_one_third=k_one_third,
            k_90=k_90,
            k_95=k_95,
            out_path=figures_dir / "fig_2_2_pca_explained_variance.png",
        )
        plot_pca_pairplot(
            Z_pca=pca_pairwise.X_val_reduced,
            y=split.y_val,
            evr=pca_pairwise.reducer.explained_variance_ratio_,
            out_path=figures_dir / "fig_2_2_pca_pairplot_pc1_pc6.png",
        )
        plot_dimred_2d_comparison(
            Z_pca_2d=pca_pairwise.X_val_reduced.iloc[:, :2],
            Z_fa_2d=fa_pairwise.X_val_reduced.iloc[:, :2],
            Z_tsne_2d=tsne_val_2d,
            y=split.y_val,
            pca_evr_2d=pca_pairwise.reducer.explained_variance_ratio_[:2],
            fa_evr_2d=_fa_explained_variance_ratios(fa_pairwise.reducer, split.X_train_scaled.values)[:2],
            out_path=figures_dir / "fig_2_2_dimred_2d_comparison.png",
        )

    return artifacts
