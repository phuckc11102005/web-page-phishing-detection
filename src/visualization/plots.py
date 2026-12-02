"""Module trực quan hóa dữ liệu & kết quả thực nghiệm (xuất hình chuẩn dpi=300 cho báo cáo)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_DPI = 300

# Bảng màu nhất quán toàn dự án (Rule 03: xanh dương cho legitimate, đỏ/cam cho phishing)
COLOR_LEGITIMATE = "#2563EB"
COLOR_PHISHING = "#DC2626"
COLOR_NEUTRAL = "#64748B"

GROUP_COLORS: dict[str, str] = {
    "URL": "#2563EB",
    "HTML": "#059669",
    "External": "#D97706",
    "Other": "#64748B",
}


def _configure_style() -> None:
    """Thiết lập phong cách biểu đồ học thuật rõ nét, hỗ trợ hiển thị tiếng Việt Unicode."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, out_path: Path, dpi: int = DEFAULT_DPI) -> None:
    """Lưu hình ảnh chất lượng cao vào outputs/figures/."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(
    y: pd.Series,
    splits_summary_df: pd.DataFrame,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ phân phối lớp `status` tổng thể và đối chiếu phân tầng trên 3 tỷ lệ 4:1, 7:3, 6:4."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.45]})

    # Biểu đồ trái: Phân phối tổng thể
    ax0 = axes[0]
    counts = [int((y == 0).sum()), int((y == 1).sum())]
    total = sum(counts)
    labels = ["Legitimate (0)", "Phishing (1)"]
    bars = ax0.bar(labels, counts, color=[COLOR_LEGITIMATE, COLOR_PHISHING], width=0.52, edgecolor="#1E293B", linewidth=0.6)
    for bar, cnt in zip(bars, counts):
        pct = cnt / total * 100.0 if total > 0 else 0.0
        ax0.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.012,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
        )
    ax0.set_title("Phân phối nhãn trên toàn bộ tập sạch", fontsize=12, fontweight="bold", pad=12)
    ax0.set_ylabel("Số lượng trang web (mẫu)", fontsize=10.5)
    ax0.set_ylim(0, max(counts) * 1.18)
    ax0.grid(axis="x", visible=False)

    # Biểu đồ phải: Đối chiếu phân tầng trên 3 tỷ lệ 4:1, 7:3, 6:4
    ax1 = axes[1]
    x_pos = np.arange(len(splits_summary_df))
    bar_w = 0.34

    train_legit = splits_summary_df["train_legitimate"].values
    train_phish = splits_summary_df["train_phishing"].values
    val_legit = splits_summary_df["val_legitimate"].values
    val_phish = splits_summary_df["val_phishing"].values

    ax1.bar(
        x_pos - bar_w / 2,
        train_legit,
        width=bar_w,
        color=COLOR_LEGITIMATE,
        alpha=0.92,
        label="Train - Legitimate (0)",
    )
    ax1.bar(
        x_pos - bar_w / 2,
        train_phish,
        width=bar_w,
        bottom=train_legit,
        color=COLOR_PHISHING,
        alpha=0.92,
        label="Train - Phishing (1)",
    )
    ax1.bar(
        x_pos + bar_w / 2,
        val_legit,
        width=bar_w,
        color="#93C5FD",
        edgecolor=COLOR_LEGITIMATE,
        linewidth=0.8,
        label="Val/Test - Legitimate (0)",
    )
    ax1.bar(
        x_pos + bar_w / 2,
        val_phish,
        width=bar_w,
        bottom=val_legit,
        color="#FCA5A5",
        edgecolor=COLOR_PHISHING,
        linewidth=0.8,
        label="Val/Test - Phishing (1)",
    )

    for idx, row in splits_summary_df.iterrows():
        ax1.text(
            idx - bar_w / 2,
            row["n_train"] + 160,
            f"n={row['n_train']:,}\n({row['train_phishing_pct']:.1f}% P)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#0F172A",
        )
        ax1.text(
            idx + bar_w / 2,
            row["n_val"] + 160,
            f"n={row['n_val']:,}\n({row['val_phishing_pct']:.1f}% P)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#0F172A",
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(splits_summary_df["ratio_label"].tolist(), fontsize=10)
    ax1.set_title("Bảo toàn tỷ lệ lớp qua 3 kịch bản chia phân tầng (stratify=y)", fontsize=12, fontweight="bold", pad=12)
    ax1.set_ylabel("Số lượng mẫu", fontsize=10.5)
    ax1.set_ylim(0, max(splits_summary_df["n_train"]) * 1.22)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, ncol=2)

    fig.suptitle(
        "Mục 2.1 – Phân Phối Nhãn Mục Tiêu (status) & Kiểm Chứng Chia Phân Tầng",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_top_correlated_features(
    correlations_df: pd.DataFrame,
    out_path: Path,
    top_n: int = 20,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ biểu đồ thanh ngang Top N đặc trưng có tương quan Pearson mạnh nhất với `status`."""
    _configure_style()
    top_df = correlations_df.head(top_n).iloc[::-1].copy()

    fig, ax = plt.subplots(figsize=(11, 7.6))
    colors = [COLOR_PHISHING if r > 0 else COLOR_LEGITIMATE for r in top_df["pearson_r"]]
    y_labels = [f"{row['feature']}  [{row['group']}]" for _, row in top_df.iterrows()]

    bars = ax.barh(y_labels, top_df["pearson_r"], color=colors, height=0.7, edgecolor="#1E293B", linewidth=0.45)
    ax.axvline(0.0, color="#0F172A", linewidth=1.0)

    for bar, r_val in zip(bars, top_df["pearson_r"]):
        offset = 0.015 if r_val >= 0 else -0.015
        ha = "left" if r_val >= 0 else "right"
        ax.text(
            r_val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{r_val:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_xlim(min(top_df["pearson_r"].min() - 0.14, -0.65), max(top_df["pearson_r"].max() + 0.14, 0.85))
    ax.set_xlabel("Hệ số tương quan Pearson (r) với nhãn status (phishing = 1)", fontsize=10.5)
    ax.set_title(
        f"Mục 2.1 – Top {len(top_df)} Đặc Trưng Tương Quan Mạnh Nhất Với Nhãn Phishing",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="y", visible=False)

    # Chú giải màu
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=COLOR_PHISHING, edgecolor="#1E293B", label="Tương quan dương (r > 0: tăng nguy cơ Phishing)"),
        Patch(facecolor=COLOR_LEGITIMATE, edgecolor="#1E293B", label="Tương quan âm (r < 0: thiên về Legitimate)"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=9.2, frameon=True)

    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_external_special_values(
    external_special_df: pd.DataFrame,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ tỷ lệ xuất hiện giá trị âm (-1 / <0) trong các đặc trưng nhóm External theo từng lớp."""
    _configure_style()
    neg_df = external_special_df[external_special_df["n_negative"] > 0].copy()
    if neg_df.empty:
        neg_df = external_special_df.head(2).copy()

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(neg_df))
    w = 0.34

    bars_legit = ax.bar(
        x - w / 2,
        neg_df["legitimate_neg_pct"],
        width=w,
        color=COLOR_LEGITIMATE,
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Legitimate (0)",
    )
    bars_phish = ax.bar(
        x + w / 2,
        neg_df["phishing_neg_pct"],
        width=w,
        color=COLOR_PHISHING,
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Phishing (1)",
    )

    for bars in (bars_legit, bars_phish):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.4,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0F172A",
            )

    x_labels = [
        f"{row['feature']}\n(Tổng <0: {row['n_negative']:,} | {row['pct_negative']:.2f}%)"
        for _, row in neg_df.iterrows()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10)
    ax.set_ylabel("Tỷ lệ mẫu mang giá trị âm (< 0) (%)", fontsize=10.5)
    ax.set_ylim(0, max(neg_df[["legitimate_neg_pct", "phishing_neg_pct"]].max().max() * 1.25, 5.0))
    ax.set_title(
        "Mục 2.1 – Phân Tích Giá Trị Đặc Biệt (-1 / Âm) Trong Nhóm Đặc Trưng External",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=9.5, frameon=True)

    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_scaling_comparison(
    X_train_raw: pd.DataFrame,
    X_train_scaled: pd.DataFrame,
    out_path: Path,
    sample_features: list[str] | None = None,
    dpi: int = DEFAULT_DPI,
) -> None:
    """So sánh thang đo trước và sau StandardScaler (fit trên tập train) cho các đặc trưng tiêu biểu."""
    _configure_style()
    default_features = ["length_url", "nb_hyperlinks", "domain_age", "domain_registration_length", "page_rank"]
    features = [f for f in (sample_features or default_features) if f in X_train_raw.columns]
    if not features:
        features = list(X_train_raw.columns[:5])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Trước chuẩn hóa (thang đo gốc chênh lệch rất lớn)
    ax0 = axes[0]
    raw_data = [X_train_raw[col].values for col in features]
    bp0 = ax0.boxplot(raw_data, tick_labels=features, patch_artist=True, showfliers=False)
    for patch in bp0["boxes"]:
        patch.set_facecolor("#93C5FD")
        patch.set_edgecolor("#1E3A8A")
    ax0.set_title("Trước chuẩn hóa (Thang đo gốc trên tập Train)", fontsize=11.5, fontweight="bold", pad=10)
    ax0.set_ylabel("Giá trị đặc trưng (ẩn điểm ngoại lai cực trị)", fontsize=10)
    ax0.tick_params(axis="x", rotation=22)

    # Sau StandardScaler (mean=0, std=1 trên tập train)
    ax1 = axes[1]
    scaled_data = [X_train_scaled[col].values for col in features]
    bp1 = ax1.boxplot(scaled_data, tick_labels=features, patch_artist=True, showfliers=False)
    for patch in bp1["boxes"]:
        patch.set_facecolor("#86EFAC")
        patch.set_edgecolor("#14532D")
    ax1.axhline(0.0, color="#DC2626", linestyle="--", linewidth=1.0, label="Trung bình = 0")
    ax1.set_title("Sau chuẩn hóa StandardScaler (fit trên tập Train)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Giá trị chuẩn hóa z-score", fontsize=10)
    ax1.tick_params(axis="x", rotation=22)
    ax1.legend(loc="upper right", fontsize=9)

    fig.suptitle(
        "Mục 2.1 – Hiệu Quả Chuẩn Hóa Thang Đo Bằng StandardScaler (Zero Data Leakage)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def _robust_limits(arr: np.ndarray, low_q: float = 0.01, high_q: float = 0.99, pad: float = 0.08) -> tuple[float, float]:
    """Tính khung nhìn P1–P99 để điểm ngoại lai cực trị không nén phần lớn phân bố."""
    lo, hi = np.quantile(arr, [low_q, high_q])
    span = max(hi - lo, 1e-6)
    return float(lo - span * pad), float(hi + span * pad)


def plot_pca_explained_variance(
    pca_full,
    k_one_third: int,
    k_90: int,
    k_95: int,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ Scree Plot và đường cong Phương sai giải thích tích lũy của PCA (Mục 2.2)."""
    _configure_style()
    evr = pca_full.explained_variance_ratio_ * 100.0
    cum_evr = np.cumsum(evr)
    n_total = len(evr)
    dims = np.arange(1, n_total + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    # Trái: Scree Plot cho 25 thành phần chính đầu tiên
    ax0 = axes[0]
    n_show = min(25, n_total)
    bar_colors = [COLOR_PHISHING if i < 6 else COLOR_LEGITIMATE for i in range(n_show)]
    ax0.bar(
        dims[:n_show],
        evr[:n_show],
        color=bar_colors,
        alpha=0.86,
        edgecolor="#1E293B",
        linewidth=0.45,
    )
    ax0.plot(dims[:n_show], evr[:n_show], color="#0F172A", marker="o", markersize=3.5, linewidth=1.2)
    for i in range(min(6, n_show)):
        ax0.text(
            dims[i],
            evr[i] + 0.25,
            f"{evr[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#991B1B",
        )
    ax0.set_title(f"Scree Plot – {n_show} thành phần chính đầu tiên", fontsize=11.8, fontweight="bold", pad=10)
    ax0.set_xlabel("Thành phần chính (PC)", fontsize=10.5)
    ax0.set_ylabel("Tỷ lệ phương sai giải thích (%)", fontsize=10.5)
    ax0.set_ylim(0, max(evr[:n_show]) * 1.18)

    from matplotlib.patches import Patch

    ax0.legend(
        handles=[
            Patch(facecolor=COLOR_PHISHING, edgecolor="#1E293B", label="PC1 – PC6 (trực quan hóa từng cặp)"),
            Patch(facecolor=COLOR_LEGITIMATE, edgecolor="#1E293B", label="PC7 – PC25"),
        ],
        loc="upper right",
        fontsize=8.8,
        frameon=True,
    )

    # Phải: Đường cong phương sai tích lũy & các mốc 1/3 chiều, 90%, 95%
    ax1 = axes[1]
    ax1.plot(dims, cum_evr, color=COLOR_LEGITIMATE, linewidth=2.2, label="Phương sai giải thích tích lũy (%)")
    ax1.fill_between(dims, cum_evr, color="#BFDBFE", alpha=0.32)

    # Mốc 1/3 chiều
    evr_one_third = cum_evr[k_one_third - 1]
    ax1.axvline(k_one_third, color="#D97706", linestyle="--", linewidth=1.3)
    ax1.scatter([k_one_third], [evr_one_third], color="#D97706", s=55, zorder=5)
    ax1.annotate(
        f"1/3 chiều (k={k_one_third})\n{evr_one_third:.1f}%",
        xy=(k_one_third, evr_one_third),
        xytext=(k_one_third + 4, evr_one_third - 14),
        fontsize=8.8,
        fontweight="bold",
        color="#92400E",
        arrowprops={"arrowstyle": "->", "color": "#D97706", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF3C7", "edgecolor": "#D97706", "alpha": 0.92},
    )

    # Mốc 90% phương sai
    evr_90 = cum_evr[k_90 - 1]
    ax1.axhline(90.0, color=COLOR_PHISHING, linestyle=":", linewidth=1.2)
    ax1.axvline(k_90, color=COLOR_PHISHING, linestyle="--", linewidth=1.3)
    ax1.scatter([k_90], [evr_90], color=COLOR_PHISHING, s=55, zorder=5)
    ax1.annotate(
        f"Ngưỡng 90% (k={k_90})\n{evr_90:.1f}%",
        xy=(k_90, evr_90),
        xytext=(max(k_90 - 20, 4), 73),
        fontsize=8.8,
        fontweight="bold",
        color="#991B1B",
        arrowprops={"arrowstyle": "->", "color": COLOR_PHISHING, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEE2E2", "edgecolor": COLOR_PHISHING, "alpha": 0.92},
    )

    # Mốc 95% phương sai
    evr_95 = cum_evr[k_95 - 1]
    ax1.axhline(95.0, color="#059669", linestyle=":", linewidth=1.1)
    ax1.axvline(k_95, color="#059669", linestyle="--", linewidth=1.2)
    ax1.scatter([k_95], [evr_95], color="#059669", s=50, zorder=5)
    ax1.annotate(
        f"Ngưỡng 95% (k={k_95})",
        xy=(k_95, evr_95),
        xytext=(min(k_95 + 3, n_total - 18), 84),
        fontsize=8.5,
        fontweight="bold",
        color="#065F46",
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.0},
    )

    ax1.set_title("Phương sai giải thích tích lũy theo số chiều PCA", fontsize=11.8, fontweight="bold", pad=10)
    ax1.set_xlabel("Số thành phần chính giữ lại (k)", fontsize=10.5)
    ax1.set_ylabel("Phương sai giải thích tích lũy (%)", fontsize=10.5)
    ax1.set_xlim(1, n_total)
    ax1.set_ylim(0, 104)
    ax1.legend(loc="lower right", fontsize=9, frameon=True)

    fig.suptitle(
        "Mục 2.2 – Phân Tích Phổ Phương Sai Giải Thích Của PCA (fit trên tập Train)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_pca_pairplot(
    Z_pca: pd.DataFrame,
    y: pd.Series,
    evr: np.ndarray,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ lưới phân tán theo từng cặp cho 6 thành phần chính đầu tiên (PC1–PC6) theo nhãn status."""
    _configure_style()
    cols = list(Z_pca.columns)
    n_comp = len(cols)

    fig, axes = plt.subplots(n_comp, n_comp, figsize=(14.5, 14.0))
    legit_mask = (y.values == 0)
    phish_mask = (y.values == 1)
    limits = {col: _robust_limits(Z_pca[col].values, 0.01, 0.99, pad=0.06) for col in cols}

    for i in range(n_comp):
        for j in range(n_comp):
            ax = axes[i, j]
            col_y = cols[i]
            col_x = cols[j]

            if i == j:
                lo, hi = limits[col_x]
                bins = np.linspace(lo, hi, 26)
                ax.hist(
                    Z_pca[col_x].values[legit_mask],
                    bins=bins,
                    density=True,
                    alpha=0.55,
                    color=COLOR_LEGITIMATE,
                    label="Legitimate (0)",
                )
                ax.hist(
                    Z_pca[col_x].values[phish_mask],
                    bins=bins,
                    density=True,
                    alpha=0.55,
                    color=COLOR_PHISHING,
                    label="Phishing (1)",
                )
                ax.set_xlim(lo, hi)
                ax.set_yticks([])
            else:
                ax.scatter(
                    Z_pca[col_x].values[legit_mask],
                    Z_pca[col_y].values[legit_mask],
                    c=COLOR_LEGITIMATE,
                    s=7,
                    alpha=0.35,
                    edgecolors="none",
                    rasterized=True,
                )
                ax.scatter(
                    Z_pca[col_x].values[phish_mask],
                    Z_pca[col_y].values[phish_mask],
                    c=COLOR_PHISHING,
                    s=7,
                    alpha=0.35,
                    edgecolors="none",
                    rasterized=True,
                )
                ax.set_xlim(limits[col_x])
                ax.set_ylim(limits[col_y])

            if i == n_comp - 1:
                ax.set_xlabel(f"{col_x} ({evr[j] * 100:.1f}%)", fontsize=9.5, fontweight="bold")
            else:
                ax.set_xticklabels([])

            if j == 0:
                ax.set_ylabel(f"{col_y} ({evr[i] * 100:.1f}%)", fontsize=9.5, fontweight="bold")
            else:
                ax.set_yticklabels([])

            ax.tick_params(labelsize=7.5)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_LEGITIMATE, markersize=8, label="Legitimate (0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_PHISHING, markersize=8, label="Phishing (1)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=2, fontsize=11, frameon=True)
    fig.suptitle(
        "Mục 2.2 – Biểu Đồ Phân Tán Từng Cặp 6 Thành Phần Chính Đầu Tiên (PC1 – PC6)\n"
        "(Tập Validation – 2.286 mẫu; khung nhìn giới hạn P1–P99 để tránh nén phân bố do ngoại lai)",
        fontsize=13.5,
        fontweight="bold",
        y=1.005,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    save_figure(fig, out_path, dpi=dpi)


def plot_dimred_2d_comparison(
    Z_pca_2d: pd.DataFrame,
    Z_fa_2d: pd.DataFrame,
    Z_tsne_2d: pd.DataFrame,
    y: pd.Series,
    pca_evr_2d: np.ndarray,
    fa_evr_2d: np.ndarray,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """So sánh trực quan không gian 2D giữa PCA, Factor Analysis và t-SNE theo nhãn status."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    legit_mask = (y.values == 0)
    phish_mask = (y.values == 1)

    panels = [
        (
            axes[0],
            Z_pca_2d,
            f"PCA 2D (tuyến tính)\nTổng phương sai 2 chiều: {np.sum(pca_evr_2d) * 100:.1f}%",
            f"PC1 ({pca_evr_2d[0] * 100:.1f}%)",
            f"PC2 ({pca_evr_2d[1] * 100:.1f}%)",
            True,
        ),
        (
            axes[1],
            Z_fa_2d,
            f"Factor Analysis 2D (nhân tố ẩn)\nPhương sai chung 2 nhân tố: {np.sum(fa_evr_2d) * 100:.1f}%",
            f"FA1 ({fa_evr_2d[0] * 100:.1f}%)",
            f"FA2 ({fa_evr_2d[1] * 100:.1f}%)",
            True,
        ),
        (
            axes[2],
            Z_tsne_2d,
            "t-SNE 2D (phi tuyến – trực quan hóa)\nBảo tồn cấu trúc lân cận cục bộ",
            "t-SNE 1",
            "t-SNE 2",
            False,
        ),
    ]

    for ax, Z_df, title, xlabel, ylabel, clip_robust in panels:
        x_vals = Z_df.iloc[:, 0].values
        y_vals = Z_df.iloc[:, 1].values
        ax.scatter(
            x_vals[legit_mask],
            y_vals[legit_mask],
            c=COLOR_LEGITIMATE,
            s=11,
            alpha=0.45,
            edgecolors="none",
            label="Legitimate (0)",
            rasterized=True,
        )
        ax.scatter(
            x_vals[phish_mask],
            y_vals[phish_mask],
            c=COLOR_PHISHING,
            s=11,
            alpha=0.45,
            edgecolors="none",
            label="Phishing (1)",
            rasterized=True,
        )
        if clip_robust:
            ax.set_xlim(_robust_limits(x_vals, 0.01, 0.99, pad=0.06))
            ax.set_ylim(_robust_limits(y_vals, 0.01, 0.99, pad=0.06))
        ax.set_title(title, fontsize=11.3, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_LEGITIMATE, markersize=8, label="Legitimate (0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_PHISHING, markersize=8, label="Phishing (1)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2, fontsize=10.5, frameon=True)
    fig.suptitle(
        "Mục 2.2 – So Sánh Khả Năng Tách Lớp & Hình Thành Cụm Trên Không Gian 2D (PCA vs. Factor Analysis vs. t-SNE)",
        fontsize=13.2,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    save_figure(fig, out_path, dpi=dpi)


def plot_group1_confusion_matrices(
    eval_results: list,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ 03 ma trận nhầm lẫn (Confusion Matrix) cho Nhóm 1 trên tập Validation (4:1)."""
    _configure_style()
    n_models = len(eval_results)
    fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 4.9))
    if n_models == 1:
        axes = [axes]

    class_names = ["Legitimate (0)", "Phishing (1)"]
    for ax, res in zip(axes, eval_results):
        cm = res.conf_matrix
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

        ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                txt_color = "white" if cm_pct[i, j] > 55 else "#0F172A"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="bold",
                    color=txt_color,
                )

        m = res.metrics_row
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names, fontsize=9.5)
        ax.set_yticklabels(class_names, fontsize=9.5)
        ax.set_xlabel("Nhãn dự đoán", fontsize=10)
        ax.set_ylabel("Nhãn thực tế", fontsize=10)
        ax.set_title(
            f"{res.model_name}\n"
            f"F1={m['val_f1']:.3f} | Recall={m['val_recall']:.3f} | FPR={m['val_fpr']:.3f}",
            fontsize=10.3,
            fontweight="bold",
            pad=10,
        )
        ax.grid(False)

    fig.suptitle(
        "Mục 2.4(b) – Ma Trận Nhầm Lẫn Các Mô Hình Nhóm 1 (Tập Validation 4:1 – Full Features)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group1_roc_curves(
    roc_curves_data: list[tuple[str, np.ndarray, np.ndarray, float]],
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ đường cong ROC & diện tích AUC so sánh các cấu hình Nhóm 1 trên tập Validation (4:1)."""
    _configure_style()
    fig, ax = plt.subplots(figsize=(8.8, 6.4))

    palette = [
        ("#64748B", "--", 1.7),
        ("#2563EB", "-", 2.2),
        ("#F97316", "-.", 2.0),
        ("#DC2626", "-", 2.5),
        ("#059669", "--", 2.0),
        ("#7C3AED", ":", 2.1),
    ]

    for idx, (label, fpr, tpr, auc_val) in enumerate(roc_curves_data):
        color, ls, lw = palette[idx % len(palette)]
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.1, label="Ngẫu nhiên (AUC = 0.5000)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("Tỷ lệ báo động giả – False Positive Rate (FPR)", fontsize=10.5)
    ax.set_ylabel("Tỷ lệ bắt trúng Phishing – True Positive Rate (Recall)", fontsize=10.5)
    ax.set_title(
        "Mục 2.4(b) – Đường Cong ROC-AUC Các Mô Hình Nhóm 1 (Tập Validation 4:1)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)

    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group1_overfitting_regularization(
    dt_depth_df: pd.DataFrame,
    dt_pruned_row: dict,
    gnb_smoothing_df: pd.DataFrame,
    best_vs: float,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ đối chứng Overfitting & Hiệu chỉnh Regularization cho Decision Tree và GaussianNB."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    # Trái: Decision Tree Train vs Val F1 theo max_depth
    ax0 = axes[0]
    x_idx = np.arange(len(dt_depth_df))
    x_labels = [s.replace("None (Unpruned)", "None") for s in dt_depth_df["max_depth_setting"].tolist()]
    tr_f1 = dt_depth_df["train_f1"].values
    va_f1 = dt_depth_df["val_f1"].values

    ax0.plot(x_idx, tr_f1, marker="o", color=COLOR_LEGITIMATE, linewidth=2.1, label="Train F1-score")
    ax0.plot(x_idx, va_f1, marker="s", color=COLOR_PHISHING, linewidth=2.1, label="Validation F1-score")
    ax0.fill_between(x_idx, va_f1, tr_f1, color="#FCA5A5", alpha=0.22, label="Khoảng cách Overfit (Train − Val)")

    # Đánh dấu mô hình Pruned (depth=10, leaf=5, ccp=0.001) tại vị trí max_depth=10
    if "10" in x_labels:
        pos10 = x_labels.index("10")
        pruned_val_f1 = float(dt_pruned_row["val_f1"])
        pruned_gap = float(dt_pruned_row["overfit_gap_f1"])
        ax0.scatter([pos10], [pruned_val_f1], color="#059669", s=110, zorder=6, marker="*", label="Pruned (d=10, leaf=5, ccp=0.001)")
        ax0.annotate(
            f"Pruned Val F1={pruned_val_f1:.3f}\n(Gap={pruned_gap:+.3f})",
            xy=(pos10, pruned_val_f1),
            xytext=(max(pos10 - 3.6, 0.2), pruned_val_f1 - 0.055),
            fontsize=8.6,
            fontweight="bold",
            color="#065F46",
            arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.2},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#DCFCE7", "edgecolor": "#059669", "alpha": 0.94},
        )

    ax0.set_xticks(x_idx)
    ax0.set_xticklabels(x_labels, fontsize=9)
    ax0.set_xlabel("Giới hạn độ sâu cây quyết định (max_depth)", fontsize=10.5)
    ax0.set_ylabel("F1-score", fontsize=10.5)
    ax0.set_ylim(max(min(va_f1.min(), tr_f1.min()) - 0.04, 0.70), 1.02)
    ax0.set_title("Decision Tree: Chẩn đoán Overfitting & Cắt tỉa (Pruning)", fontsize=11.5, fontweight="bold", pad=10)
    ax0.legend(loc="lower right", fontsize=8.4, frameon=True)

    # Phải: GaussianNB tinh chỉnh var_smoothing
    ax1 = axes[1]
    vs_vals = gnb_smoothing_df["var_smoothing"].values
    ax1.plot(vs_vals, gnb_smoothing_df["train_f1"].values, marker="o", color=COLOR_LEGITIMATE, linewidth=2.0, label="Train F1-score")
    ax1.plot(vs_vals, gnb_smoothing_df["val_f1"].values, marker="s", color=COLOR_PHISHING, linewidth=2.0, label="Validation F1-score")
    ax1.plot(vs_vals, gnb_smoothing_df["val_roc_auc"].values, marker="^", color="#059669", linestyle="--", linewidth=1.8, label="Validation ROC-AUC")

    best_row = gnb_smoothing_df.loc[gnb_smoothing_df["val_f1"].idxmax()]
    ax1.axvline(best_vs, color="#D97706", linestyle="--", linewidth=1.3)
    ax1.annotate(
        f"Tối ưu vs={best_vs:.0e}\nVal F1={best_row['val_f1']:.3f}",
        xy=(best_vs, best_row["val_f1"]),
        xytext=(best_vs * 0.015 if best_vs >= 1e-3 else best_vs * 20, best_row["val_f1"] - 0.08),
        fontsize=8.8,
        fontweight="bold",
        color="#92400E",
        arrowprops={"arrowstyle": "->", "color": "#D97706", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF3C7", "edgecolor": "#D97706", "alpha": 0.94},
    )

    ax1.set_xscale("log")
    ax1.set_xlabel("Siêu tham số làm mượt phương sai (var_smoothing – thang log)", fontsize=10.5)
    ax1.set_ylabel("Điểm đánh giá (F1 / ROC-AUC)", fontsize=10.5)
    ax1.set_title("Gaussian Naïve Bayes: Hiệu quả tinh chỉnh var_smoothing", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", fontsize=8.8, frameon=True)

    fig.suptitle(
        "Mục 2.4(a) – Chẩn Đoán Overfitting & Tác Động Của Regularization (Nhóm 1 – Full Features 4:1)",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group1_feature_importance(
    fi_df: pd.DataFrame,
    out_path: Path,
    top_n: int = 15,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ Top N đặc trưng quan trọng nhất (Gini Importance) của Decision Tree đã cắt tỉa."""
    _configure_style()
    top_df = fi_df.head(top_n).iloc[::-1].copy()

    fig, ax = plt.subplots(figsize=(10.8, 6.8))
    colors = [GROUP_COLORS.get(g, COLOR_NEUTRAL) for g in top_df["group"]]
    labels = [f"{row['feature']}  [{row['group']}]" for _, row in top_df.iterrows()]

    bars = ax.barh(labels, top_df["importance_pct"], color=colors, height=0.7, edgecolor="#1E293B", linewidth=0.5)
    for bar, pct in zip(bars, top_df["importance_pct"]):
        ax.text(
            pct + 0.6,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.2f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_xlim(0, max(top_df["importance_pct"].max() * 1.18, 10.0))
    ax.set_xlabel("Mức độ quan trọng đặc trưng – Gini Importance (%)", fontsize=10.5)
    ax.set_title(
        f"Mục 2.4(b) – Top {len(top_df)} Đặc Trưng Quan Trọng Nhất Của Decision Tree Đã Cắt Tỉa",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", visible=False)

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=GROUP_COLORS["External"], edgecolor="#1E293B", label="Nhóm External (WHOIS, Google Index, PageRank...)"),
        Patch(facecolor=GROUP_COLORS["HTML"], edgecolor="#1E293B", label="Nhóm HTML/DOM (Hyperlinks, Title, Media...)"),
        Patch(facecolor=GROUP_COLORS["URL"], edgecolor="#1E293B", label="Nhóm URL (Cấu trúc đường dẫn – trích xuất sớm)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.8, frameon=True)

    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)
