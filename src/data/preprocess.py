"""Module tiền xử lý dữ liệu (Mục 2.1): đọc dữ liệu, thống kê sơ bộ, làm sạch,
chia mẫu phân tầng dùng chung (4:1, 7:3, 6:4) và chuẩn hóa không rò rỉ dữ liệu.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

# ---------------------------------------------------------------------------
# Phân nhóm 87 đặc trưng theo tài liệu gốc (Hannousse & Yahiouche, 2021)
# và Rule 01 (URL: 56, HTML/Content: 24, External: 7)
# ---------------------------------------------------------------------------
URL_FEATURES: tuple[str, ...] = (
    "length_url",
    "length_hostname",
    "ip",
    "nb_dots",
    "nb_hyphens",
    "nb_at",
    "nb_qm",
    "nb_and",
    "nb_or",
    "nb_eq",
    "nb_underscore",
    "nb_tilde",
    "nb_percent",
    "nb_slash",
    "nb_star",
    "nb_colon",
    "nb_comma",
    "nb_semicolumn",
    "nb_dollar",
    "nb_space",
    "nb_www",
    "nb_com",
    "nb_dslash",
    "http_in_path",
    "https_token",
    "ratio_digits_url",
    "ratio_digits_host",
    "punycode",
    "port",
    "tld_in_path",
    "tld_in_subdomain",
    "abnormal_subdomain",
    "nb_subdomains",
    "prefix_suffix",
    "random_domain",
    "shortening_service",
    "path_extension",
    "nb_redirection",
    "nb_external_redirection",
    "length_words_raw",
    "char_repeat",
    "shortest_words_raw",
    "shortest_word_host",
    "shortest_word_path",
    "longest_words_raw",
    "longest_word_host",
    "longest_word_path",
    "avg_words_raw",
    "avg_word_host",
    "avg_word_path",
    "phish_hints",
    "domain_in_brand",
    "brand_in_subdomain",
    "brand_in_path",
    "suspecious_tld",
    "statistical_report",
)

HTML_FEATURES: tuple[str, ...] = (
    "nb_hyperlinks",
    "ratio_intHyperlinks",
    "ratio_extHyperlinks",
    "ratio_nullHyperlinks",
    "nb_extCSS",
    "ratio_intRedirection",
    "ratio_extRedirection",
    "ratio_intErrors",
    "ratio_extErrors",
    "login_form",
    "external_favicon",
    "links_in_tags",
    "submit_email",
    "ratio_intMedia",
    "ratio_extMedia",
    "sfh",
    "iframe",
    "popup_window",
    "safe_anchor",
    "onmouseover",
    "right_clic",
    "empty_title",
    "domain_in_title",
    "domain_with_copyright",
)

EXTERNAL_FEATURES: tuple[str, ...] = (
    "whois_registered_domain",
    "domain_registration_length",
    "domain_age",
    "web_traffic",
    "dns_record",
    "google_index",
    "page_rank",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "URL": URL_FEATURES,
    "HTML": HTML_FEATURES,
    "External": EXTERNAL_FEATURES,
}

SPLIT_RATIO_LABELS: dict[str, str] = {
    "split_4_1": "4:1 (80% - 20%)",
    "split_7_3": "7:3 (70% - 30%)",
    "split_6_4": "6:4 (60% - 40%)",
}


@dataclass
class DatasetSplit:
    """Chứa một phép chia train/validation phân tầng và dữ liệu đã chuẩn hóa không rò rỉ."""

    split_name: str
    test_size: float
    random_state: int
    scaler_name: str
    feature_names: list[str]
    X_train_raw: pd.DataFrame
    X_val_raw: pd.DataFrame
    X_train_scaled: pd.DataFrame
    X_val_scaled: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    url_train: pd.Series | None
    url_val: pd.Series | None
    scaler: StandardScaler | MinMaxScaler | RobustScaler


@dataclass
class PreprocessArtifacts:
    """Tổng hợp toàn bộ kết quả của giai đoạn Tiền xử lý dữ liệu (Mục 2.1)."""

    raw_df: pd.DataFrame
    cleaned_df: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    urls: pd.Series
    overview: dict[str, Any]
    quality_report: dict[str, Any]
    cleaning_summary: dict[str, Any]
    external_special_df: pd.DataFrame
    stats_before_df: pd.DataFrame
    stats_after_df: pd.DataFrame
    correlations_df: pd.DataFrame
    splits: dict[str, DatasetSplit]
    splits_summary_df: pd.DataFrame


def get_feature_group(column_name: str) -> str:
    """Trả về tên nhóm đặc trưng ('URL', 'HTML', 'External' hoặc 'Other')."""
    for group_name, cols in FEATURE_GROUPS.items():
        if column_name in cols:
            return group_name
    return "Other"


def get_active_feature_groups(feature_columns: list[str] | pd.Index) -> dict[str, list[str]]:
    """Phân loại danh sách cột đặc trưng hiện hành theo 3 nhóm URL / HTML / External."""
    col_set = set(feature_columns)
    return {
        group_name: [col for col in cols if col in col_set]
        for group_name, cols in FEATURE_GROUPS.items()
    }


def load_raw_dataset(csv_path: Path) -> pd.DataFrame:
    """Đọc bộ dữ liệu gốc Web Page Phishing Detection từ data/raw/."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu tại {csv_path}. "
            "Vui lòng tải từ Kaggle theo hướng dẫn trong DATA_AND_EXPERIMENTS_GUIDE.txt."
        )
    return pd.read_csv(csv_path)


def build_scaler(scaler_name: str = "standard") -> StandardScaler | MinMaxScaler | RobustScaler:
    """Khởi tạo bộ chuẩn hóa thang đo (chỉ fit trên tập train để tránh rò rỉ dữ liệu)."""
    scalers = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
    }
    if scaler_name not in scalers:
        raise ValueError(f"Scaler không hợp lệ: {scaler_name}. Chọn trong {list(scalers)}")
    return scalers[scaler_name]()


def summarize_structure(
    df: pd.DataFrame,
    id_col: str = "url",
    target_col: str = "status",
) -> dict[str, Any]:
    """Thống kê sơ bộ cấu trúc bộ dữ liệu gốc (số bản ghi, 89 cột theo 3 nhóm, kiểu dữ liệu, nhãn)."""
    feature_cols = [c for c in df.columns if c not in (id_col, target_col)]
    grouped = get_active_feature_groups(feature_cols)
    mapped_cols = {c for cols in grouped.values() for c in cols}
    unmapped_cols = [c for c in feature_cols if c not in mapped_cols]

    class_counts = df[target_col].value_counts(dropna=False).to_dict()
    total_rows = len(df)
    class_ratios = {
        str(k): round(float(v) / total_rows * 100.0, 2) if total_rows > 0 else 0.0
        for k, v in class_counts.items()
    }
    dtypes_summary = {str(k): int(v) for k, v in df.dtypes.value_counts().items()}

    return {
        "n_rows_raw": total_rows,
        "n_cols_raw": int(df.shape[1]),
        "id_column": id_col,
        "target_column": target_col,
        "n_features_raw": len(feature_cols),
        "group_counts_raw": {k: len(v) for k, v in grouped.items()},
        "unmapped_features": unmapped_cols,
        "dtypes_summary": dtypes_summary,
        "class_counts_raw": {str(k): int(v) for k, v in class_counts.items()},
        "class_ratios_pct_raw": class_ratios,
    }


def inspect_data_quality(
    df: pd.DataFrame,
    id_col: str = "url",
    target_col: str = "status",
) -> dict[str, Any]:
    """Kiểm tra lỗi dữ liệu: NaN, trùng lặp (full/URL/feature), cột phương sai 0, giá trị âm."""
    feature_cols = [c for c in df.columns if c not in (id_col, target_col)]
    X_raw = df[feature_cols]

    missing_per_col = df.isna().sum()
    missing_cols = {col: int(cnt) for col, cnt in missing_per_col.items() if cnt > 0}

    full_duplicates = int(df.duplicated().sum())
    url_duplicates = int(df[id_col].duplicated().sum()) if id_col in df.columns else 0
    feature_duplicates = int(X_raw.duplicated().sum())

    url_dup_label_conflicts = 0
    if url_duplicates > 0 and id_col in df.columns and target_col in df.columns:
        dup_groups = df[df[id_col].duplicated(keep=False)].groupby(id_col)[target_col].nunique()
        url_dup_label_conflicts = int((dup_groups > 1).sum())

    zero_variance_cols: list[dict[str, Any]] = []
    for col in feature_cols:
        if X_raw[col].nunique(dropna=False) <= 1:
            const_val = X_raw[col].iloc[0] if len(X_raw) > 0 else np.nan
            zero_variance_cols.append(
                {
                    "feature": col,
                    "group": get_feature_group(col),
                    "constant_value": float(const_val) if pd.notna(const_val) else None,
                }
            )

    negative_cols: dict[str, dict[str, Any]] = {}
    numeric_cols = X_raw.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        neg_mask = X_raw[col] < 0
        if neg_mask.any():
            neg_count = int(neg_mask.sum())
            neg_vals = {
                str(k): int(v) for k, v in X_raw.loc[neg_mask, col].value_counts().head(5).items()
            }
            negative_cols[col] = {
                "group": get_feature_group(col),
                "negative_count": neg_count,
                "negative_pct": round(neg_count / len(df) * 100.0, 2),
                "top_negative_values": neg_vals,
            }

    return {
        "total_missing_cells": int(df.isna().sum().sum()),
        "missing_columns": missing_cols,
        "full_duplicates": full_duplicates,
        "url_duplicates": url_duplicates,
        "url_dup_label_conflicts": url_dup_label_conflicts,
        "feature_duplicates": feature_duplicates,
        "zero_variance_columns": zero_variance_cols,
        "negative_value_columns": negative_cols,
    }


def analyze_external_special_values(
    df: pd.DataFrame,
    target_col: str = "status",
) -> pd.DataFrame:
    """Phân tích chi tiết 7 đặc trưng nhóm External, tập trung vào giá trị đặc biệt (-1 / <0)."""
    records: list[dict[str, Any]] = []
    n_total = len(df)
    legit_mask = df[target_col] == "legitimate"
    phish_mask = df[target_col] == "phishing"

    for col in EXTERNAL_FEATURES:
        if col not in df.columns:
            continue
        series = df[col]
        neg_mask = series < 0
        minus_one_mask = series == -1
        valid_series = series[~neg_mask]

        n_neg = int(neg_mask.sum())
        n_minus_one = int(minus_one_mask.sum())
        n_other_neg = n_neg - n_minus_one

        legit_neg_pct = float(neg_mask[legit_mask].mean() * 100.0) if legit_mask.any() else 0.0
        phish_neg_pct = float(neg_mask[phish_mask].mean() * 100.0) if phish_mask.any() else 0.0

        if n_neg > 0:
            strategy = (
                "Giữ nguyên giá trị mã hóa âm (không xóa bản ghi) vì phản ánh "
                "trạng thái không tra cứu được WHOIS và mang tín hiệu phân biệt lớp."
            )
        else:
            strategy = "Không có giá trị âm; chuẩn hóa trực tiếp bằng StandardScaler trên tập train."

        records.append(
            {
                "feature": col,
                "n_negative": n_neg,
                "pct_negative": round(n_neg / n_total * 100.0, 2) if n_total > 0 else 0.0,
                "n_eq_minus_1": n_minus_one,
                "n_other_negative": n_other_neg,
                "legitimate_neg_pct": round(legit_neg_pct, 2),
                "phishing_neg_pct": round(phish_neg_pct, 2),
                "min_value": float(series.min()),
                "max_value": float(series.max()),
                "valid_mean": round(float(valid_series.mean()), 4) if len(valid_series) > 0 else np.nan,
                "valid_median": round(float(valid_series.median()), 4) if len(valid_series) > 0 else np.nan,
                "handling_strategy": strategy,
            }
        )
    return pd.DataFrame(records)


def compute_descriptive_stats(X: pd.DataFrame) -> pd.DataFrame:
    """Tính bảng thống kê mô tả đầy đủ (mean, std, min, quartiles, max, skewness)."""
    records: list[dict[str, Any]] = []
    for col in X.columns:
        s = X[col]
        q25, median, q75 = s.quantile([0.25, 0.50, 0.75]).values
        records.append(
            {
                "feature": col,
                "group": get_feature_group(col),
                "dtype": str(s.dtype),
                "count": int(s.count()),
                "missing": int(s.isna().sum()),
                "n_unique": int(s.nunique(dropna=True)),
                "mean": round(float(s.mean()), 6),
                "std": round(float(s.std(ddof=1)), 6),
                "min": round(float(s.min()), 6),
                "q25": round(float(q25), 6),
                "median": round(float(median), 6),
                "q75": round(float(q75), 6),
                "max": round(float(s.max()), 6),
                "skewness": round(float(s.skew()), 6),
            }
        )
    return pd.DataFrame(records)


def clean_and_separate(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """Làm sạch dữ liệu, tách cột định danh `url`, mã hóa `status` và loại cột phương sai 0."""
    id_col = cfg["dataset"]["id_column"]
    target_col = cfg["dataset"]["target_column"]
    label_mapping: dict[str, int] = cfg["dataset"]["label_mapping"]
    drop_zero_var: bool = bool(cfg["preprocessing"].get("drop_zero_variance", True))

    if id_col not in df.columns or target_col not in df.columns:
        raise ValueError(f"Thiếu cột bắt buộc '{id_col}' hoặc '{target_col}' trong dữ liệu.")

    cleaned = df.copy()
    n_before = len(cleaned)

    # 1. Loại bỏ bản ghi thiếu nhãn (nếu có)
    n_missing_target = int(cleaned[target_col].isna().sum())
    if n_missing_target > 0:
        cleaned = cleaned.dropna(subset=[target_col])

    # 2. Loại bỏ bản ghi trùng lặp hoàn toàn
    n_full_dup_dropped = int(cleaned.duplicated().sum())
    if n_full_dup_dropped > 0:
        cleaned = cleaned.drop_duplicates(keep="first")

    # 3. Loại bỏ bản ghi trùng lặp theo `url` (giữ bản ghi đầu tiên) để tránh rò rỉ URL giữa train/val
    n_url_dup_dropped = int(cleaned[id_col].duplicated().sum())
    if n_url_dup_dropped > 0:
        cleaned = cleaned.drop_duplicates(subset=[id_col], keep="first")

    cleaned = cleaned.reset_index(drop=True)

    # 4. Tách riêng cột định danh `url` khỏi ma trận đặc trưng X
    urls = cleaned[id_col].astype(str).copy()

    # 5. Mã hóa nhãn `status` (legitimate=0, phishing=1)
    y_mapped = cleaned[target_col].map(label_mapping)
    if y_mapped.isna().any():
        unknown = sorted(cleaned.loc[y_mapped.isna(), target_col].unique().tolist())
        raise ValueError(f"Phát hiện giá trị nhãn không nằm trong label_mapping: {unknown}")
    y = y_mapped.astype(int)
    y.name = target_col

    # 6. Tách ma trận đặc trưng X và đảm bảo toàn bộ là kiểu số
    X = cleaned.drop(columns=[id_col, target_col]).copy()
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise ValueError(f"Phát hiện cột đặc trưng không phải dạng số: {non_numeric}")

    # 7. Loại bỏ các cột phương sai bằng 0 (constant features) theo cấu hình
    dropped_zero_var_cols: list[str] = []
    if drop_zero_var:
        dropped_zero_var_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
        if dropped_zero_var_cols:
            X = X.drop(columns=dropped_zero_var_cols)

    # Cập nhật cleaned_df đồng bộ với X, urls, y
    cleaned_out = pd.concat([urls.rename(id_col), X, y.rename(target_col)], axis=1)

    active_groups = get_active_feature_groups(X.columns)
    cleaning_summary = {
        "n_rows_before": n_before,
        "n_rows_after": len(cleaned_out),
        "n_missing_target_dropped": n_missing_target,
        "n_full_duplicates_dropped": n_full_dup_dropped,
        "n_url_duplicates_dropped": n_url_dup_dropped,
        "n_features_before": int(df.shape[1] - 2),
        "n_features_after": int(X.shape[1]),
        "dropped_zero_variance_cols": dropped_zero_var_cols,
        "active_group_counts": {k: len(v) for k, v in active_groups.items()},
        "class_counts_after": {
            "legitimate": int((y == 0).sum()),
            "phishing": int((y == 1).sum()),
        },
    }
    return cleaned_out, X, y, urls, cleaning_summary


def create_stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    urls: pd.Series | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
    scaler_name: str = "standard",
    split_name: str = "split_4_1",
) -> DatasetSplit:
    """Chia dữ liệu phân tầng (stratify=y) và chuẩn hóa CHỈ fit trên tập train (Zero Leakage)."""
    if urls is not None:
        X_train_raw, X_val_raw, y_train, y_val, url_train, url_val = train_test_split(
            X,
            y,
            urls,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )
    else:
        X_train_raw, X_val_raw, y_train, y_val = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )
        url_train, url_val = None, None

    # Tuyệt đối chỉ fit scaler trên tập train
    scaler = build_scaler(scaler_name)
    X_train_arr = scaler.fit_transform(X_train_raw)
    X_val_arr = scaler.transform(X_val_raw)

    X_train_scaled = pd.DataFrame(X_train_arr, columns=X.columns, index=X_train_raw.index)
    X_val_scaled = pd.DataFrame(X_val_arr, columns=X.columns, index=X_val_raw.index)

    return DatasetSplit(
        split_name=split_name,
        test_size=test_size,
        random_state=random_state,
        scaler_name=scaler_name,
        feature_names=list(X.columns),
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_train_scaled=X_train_scaled,
        X_val_scaled=X_val_scaled,
        y_train=y_train,
        y_val=y_val,
        url_train=url_train,
        url_val=url_val,
        scaler=scaler,
    )


def create_all_splits(
    X: pd.DataFrame,
    y: pd.Series,
    urls: pd.Series | None,
    cfg: dict[str, Any],
) -> dict[str, DatasetSplit]:
    """Tạo đầy đủ 03 phép chia phân tầng dùng chung cho cả nhóm (4:1, 7:3, 6:4)."""
    random_state = int(cfg["project"]["random_seed"])
    scaler_name = str(cfg["preprocessing"]["scaler"])
    ratios: dict[str, float] = cfg["splits"]["ratios"]

    splits: dict[str, DatasetSplit] = {}
    for split_name, test_size in ratios.items():
        splits[split_name] = create_stratified_split(
            X=X,
            y=y,
            urls=urls,
            test_size=float(test_size),
            random_state=random_state,
            scaler_name=scaler_name,
            split_name=split_name,
        )
    return splits


def summarize_splits(splits: dict[str, DatasetSplit]) -> pd.DataFrame:
    """Tạo bảng tóm tắt số mẫu và tỷ lệ cân bằng lớp của 3 kịch bản chia phân tầng."""
    rows: list[dict[str, Any]] = []
    for name, sp in splits.items():
        n_train = len(sp.y_train)
        n_val = len(sp.y_val)
        train_legit = int((sp.y_train == 0).sum())
        train_phish = int((sp.y_train == 1).sum())
        val_legit = int((sp.y_val == 0).sum())
        val_phish = int((sp.y_val == 1).sum())
        rows.append(
            {
                "split_name": name,
                "ratio_label": SPLIT_RATIO_LABELS.get(name, f"{1 - sp.test_size:.0%}:{sp.test_size:.0%}"),
                "test_size": sp.test_size,
                "n_train": n_train,
                "n_val": n_val,
                "train_legitimate": train_legit,
                "train_phishing": train_phish,
                "train_phishing_pct": round(train_phish / n_train * 100.0, 2),
                "val_legitimate": val_legit,
                "val_phishing": val_phish,
                "val_phishing_pct": round(val_phish / n_val * 100.0, 2),
                "scaler": sp.scaler_name,
                "random_state": sp.random_state,
            }
        )
    return pd.DataFrame(rows)


def compute_stats_after_scaling(split: DatasetSplit) -> pd.DataFrame:
    """Tính thống kê sau chuẩn hóa trên tập train và validation của một phép chia.

    Giúp đối chứng trực quan: tập train có mean≈0, std≈1, trong khi tập validation
    được transform bằng tham số của train (không fit lại) nên giá trị mean/std lệch nhẹ quanh 0 và 1.
    """
    train_stats = compute_descriptive_stats(split.X_train_scaled).add_prefix("train_")
    train_stats = train_stats.rename(
        columns={
            "train_feature": "feature",
            "train_group": "group",
        }
    )
    val_stats = compute_descriptive_stats(split.X_val_scaled)[
        ["feature", "mean", "std", "min", "median", "max", "skewness"]
    ].add_prefix("val_")
    val_stats = val_stats.rename(columns={"val_feature": "feature"})

    merged = train_stats[
        [
            "feature",
            "group",
            "train_mean",
            "train_std",
            "train_min",
            "train_q25",
            "train_median",
            "train_q75",
            "train_max",
            "train_skewness",
        ]
    ].merge(val_stats, on="feature", how="left")
    return merged


def compute_target_correlations(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Tính tương quan Pearson giữa từng đặc trưng với nhãn đích `status` (phishing=1)."""
    corr_series = X.corrwith(y).dropna()
    corr_df = pd.DataFrame(
        {
            "feature": corr_series.index,
            "group": [get_feature_group(c) for c in corr_series.index],
            "pearson_r": corr_series.values,
            "abs_pearson_r": np.abs(corr_series.values),
        }
    )
    corr_df = corr_df.sort_values("abs_pearson_r", ascending=False).reset_index(drop=True)
    corr_df["pearson_r"] = corr_df["pearson_r"].round(4)
    corr_df["abs_pearson_r"] = corr_df["abs_pearson_r"].round(4)
    return corr_df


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


def export_preprocessing_tables(
    artifacts: PreprocessArtifacts,
    tables_dir: Path,
) -> list[Path]:
    """Xuất toàn bộ bảng thống kê Mục 2.1 ra CSV và Markdown vào `outputs/tables/`."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    ov = artifacts.overview
    qr = artifacts.quality_report
    cs = artifacts.cleaning_summary

    overview_rows = [
        ("Số bản ghi dữ liệu gốc", ov["n_rows_raw"]),
        ("Tổng số cột dữ liệu gốc", ov["n_cols_raw"]),
        ("Số đặc trưng nhóm URL (gốc -> sau làm sạch)", f"{ov['group_counts_raw']['URL']} -> {cs['active_group_counts']['URL']}"),
        ("Số đặc trưng nhóm HTML (gốc -> sau làm sạch)", f"{ov['group_counts_raw']['HTML']} -> {cs['active_group_counts']['HTML']}"),
        ("Số đặc trưng nhóm External (gốc -> sau làm sạch)", f"{ov['group_counts_raw']['External']} -> {cs['active_group_counts']['External']}"),
        ("Tổng số đặc trưng đầu vào X (gốc -> sau làm sạch)", f"{cs['n_features_before']} -> {cs['n_features_after']}"),
        ("Phân phối nhãn gốc (legitimate / phishing)", f"{ov['class_counts_raw'].get('legitimate', 0)} ({ov['class_ratios_pct_raw'].get('legitimate', 0)}%) / {ov['class_counts_raw'].get('phishing', 0)} ({ov['class_ratios_pct_raw'].get('phishing', 0)}%)"),
        ("Tổng số ô khuyết (NaN)", qr["total_missing_cells"]),
        ("Số bản ghi trùng lặp hoàn toàn (89 cột)", qr["full_duplicates"]),
        ("Số bản ghi trùng lặp cột `url` (đã loại bỏ)", cs["n_url_duplicates_dropped"]),
        ("Số bản ghi trùng vector đặc trưng (giữ nguyên)", qr["feature_duplicates"]),
        ("Số cột phương sai bằng 0 đã loại bỏ", len(cs["dropped_zero_variance_cols"])),
        ("Danh sách cột phương sai bằng 0", ", ".join(cs["dropped_zero_variance_cols"]) or "Không có"),
        ("Số bản ghi sạch cuối cùng", cs["n_rows_after"]),
        ("Phân phối nhãn sau làm sạch (0=legitimate / 1=phishing)", f"{cs['class_counts_after']['legitimate']} / {cs['class_counts_after']['phishing']}"),
    ]
    overview_df = pd.DataFrame(overview_rows, columns=["Hạng mục", "Giá trị"])

    files_to_save: dict[str, pd.DataFrame] = {
        "table_2_1_dataset_overview.csv": overview_df,
        "table_2_1_external_special_values.csv": artifacts.external_special_df,
        "table_2_1_stats_before_scaling.csv": artifacts.stats_before_df,
        "table_2_1_stats_after_scaling.csv": artifacts.stats_after_df,
        "table_2_1_splits_summary.csv": artifacts.splits_summary_df,
        "table_2_1_top_correlations.csv": artifacts.correlations_df,
    }

    for filename, df_out in files_to_save.items():
        csv_path = tables_dir / filename
        df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")
        saved_paths.append(csv_path)

    # Xuất thêm bản tóm tắt Markdown để chèn trực tiếp vào Báo cáo Chương 3
    md_path = tables_dir / "table_2_1_preprocessing_summary.md"
    top15_corr = artifacts.correlations_df.head(15)
    md_content = (
        "# Tổng Hợp Kết Quả Tiền Xử Lý Dữ Liệu (Mục 2.1)\n\n"
        "## 1. Tổng Quan Cấu Trúc & Làm Sạch Dữ Liệu\n\n"
        f"{_df_to_markdown(overview_df)}\n"
        "## 2. Phân Tích Giá Trị Đặc Biệt Nhóm External (`-1` / Giá Trị Âm)\n\n"
        f"{_df_to_markdown(artifacts.external_special_df)}\n"
        "## 3. Tóm Tắt 03 Kịch Bản Chia Phân Tầng Dùng Chung (Zero Data Leakage)\n\n"
        f"{_df_to_markdown(artifacts.splits_summary_df)}\n"
        "## 4. Top 15 Đặc Trưng Tương Quan Mạnh Nhất Với Nhãn `status` (`phishing=1`)\n\n"
        f"{_df_to_markdown(top15_corr)}\n"
    )
    md_path.write_text(md_content, encoding="utf-8")
    saved_paths.append(md_path)

    return saved_paths


def prepare_preprocessed_data(cfg: dict[str, Any], repo_root: Path) -> PreprocessArtifacts:
    """Hàm dùng chung cho toàn bộ nhóm: tải, làm sạch, mã hóa và tạo 3 tập chia phân tầng."""
    raw_csv = repo_root / cfg["dataset"]["raw_path"]
    id_col = cfg["dataset"]["id_column"]
    target_col = cfg["dataset"]["target_column"]

    raw_df = load_raw_dataset(raw_csv)
    overview = summarize_structure(raw_df, id_col=id_col, target_col=target_col)
    quality_report = inspect_data_quality(raw_df, id_col=id_col, target_col=target_col)
    external_special_df = analyze_external_special_values(raw_df, target_col=target_col)

    cleaned_df, X, y, urls, cleaning_summary = clean_and_separate(raw_df, cfg)
    stats_before_df = compute_descriptive_stats(X)
    correlations_df = compute_target_correlations(X, y)

    splits = create_all_splits(X, y, urls, cfg)
    splits_summary_df = summarize_splits(splits)

    # Dùng phép chia chuẩn 4:1 (hoặc phép chia đầu tiên) để minh họa thống kê sau StandardScaler
    primary_split_name = "split_4_1" if "split_4_1" in splits else next(iter(splits))
    stats_after_df = compute_stats_after_scaling(splits[primary_split_name])

    return PreprocessArtifacts(
        raw_df=raw_df,
        cleaned_df=cleaned_df,
        X=X,
        y=y,
        urls=urls,
        overview=overview,
        quality_report=quality_report,
        cleaning_summary=cleaning_summary,
        external_special_df=external_special_df,
        stats_before_df=stats_before_df,
        stats_after_df=stats_after_df,
        correlations_df=correlations_df,
        splits=splits,
        splits_summary_df=splits_summary_df,
    )


def run_preprocessing_stage(
    cfg: dict[str, Any],
    repo_root: Path,
    save_outputs: bool = True,
) -> PreprocessArtifacts:
    """Chạy trọn vẹn Giai đoạn 2.1 (Tiền xử lý): xuất bảng, hình ảnh (dpi=300) và dữ liệu trung gian."""
    from src.visualization.plots import (
        plot_class_distribution,
        plot_external_special_values,
        plot_scaling_comparison,
        plot_top_correlated_features,
    )

    artifacts = prepare_preprocessed_data(cfg, repo_root)

    if save_outputs:
        interim_path = repo_root / "data" / "interim" / "dataset_cleaned.csv"
        interim_path.parent.mkdir(parents=True, exist_ok=True)
        artifacts.cleaned_df.to_csv(interim_path, index=False, encoding="utf-8")

        tables_dir = repo_root / "outputs" / "tables"
        export_preprocessing_tables(artifacts, tables_dir)

        figures_dir = repo_root / "outputs" / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        plot_class_distribution(
            y=artifacts.y,
            splits_summary_df=artifacts.splits_summary_df,
            out_path=figures_dir / "fig_2_1_class_distribution.png",
        )
        plot_top_correlated_features(
            correlations_df=artifacts.correlations_df,
            out_path=figures_dir / "fig_2_1_top_correlated_features.png",
            top_n=20,
        )
        plot_external_special_values(
            external_special_df=artifacts.external_special_df,
            out_path=figures_dir / "fig_2_1_external_special_values.png",
        )
        primary_split = artifacts.splits["split_4_1"]
        plot_scaling_comparison(
            X_train_raw=primary_split.X_train_raw,
            X_train_scaled=primary_split.X_train_scaled,
            out_path=figures_dir / "fig_2_1_scaling_comparison.png",
        )

    return artifacts
