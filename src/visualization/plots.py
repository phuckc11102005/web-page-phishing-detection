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


# ---------------------------------------------------------------------------
# Biểu đồ Mục 2.3 – Phân cụm không giám sát (K-Means & DBSCAN)
# ---------------------------------------------------------------------------

def plot_kmeans_elbow_silhouette(
    kmeans_sweep_df: pd.DataFrame,
    selected_k: int,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ 3 biểu đồ định lượng chọn k cho K-Means: Elbow (Inertia), Silhouette và ARI/NMI/Purity."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3))

    space_styles = {
        "Full_Scaled": ("#0F172A", "o", "-", 2.1),
        "PCA_90pct": ("#2563EB", "s", "--", 1.9),
        "PCA_1_3_Dim": ("#059669", "^", "-.", 1.9),
        "PCA_Compact": ("#DC2626", "D", "-", 2.3),
    }

    # Panel 1: Đường cong Elbow (Inertia chuẩn hóa về k=2 để so sánh cùng thang giữa các số chiều)
    ax0 = axes[0]
    for skey, (color, marker, ls, lw) in space_styles.items():
        sub = kmeans_sweep_df[kmeans_sweep_df["space_key"] == skey].sort_values("k")
        if sub.empty:
            continue
        label = str(sub["feature_space"].iloc[0])
        ax0.plot(
            sub["k"].values,
            sub["inertia_norm"].values * 100.0,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=lw,
            markersize=6,
            label=label,
        )
    ax0.axvline(selected_k, color="#D97706", linestyle=":", linewidth=1.6)
    ax0.text(
        selected_k + 0.08,
        96.5,
        f"Chọn k = {selected_k}",
        fontsize=9,
        fontweight="bold",
        color="#B45309",
    )
    ax0.set_xticks(sorted(kmeans_sweep_df["k"].unique()))
    ax0.set_xlabel("Số cụm (k)", fontsize=10.5)
    ax0.set_ylabel("Inertia chuẩn hóa (% so với k = 2)", fontsize=10.5)
    ax0.set_title("Phương pháp Elbow (Inertia theo k)", fontsize=11.5, fontweight="bold", pad=10)
    ax0.legend(loc="lower left", fontsize=8.0, frameon=True)

    # Panel 2: Silhouette Score theo k trên 4 không gian đặc trưng
    ax1 = axes[1]
    for skey, (color, marker, ls, lw) in space_styles.items():
        sub = kmeans_sweep_df[kmeans_sweep_df["space_key"] == skey].sort_values("k")
        if sub.empty:
            continue
        label = str(sub["feature_space"].iloc[0])
        ax1.plot(
            sub["k"].values,
            sub["silhouette"].values,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=lw,
            markersize=6,
            label=label,
        )
    ax1.axvline(selected_k, color="#D97706", linestyle=":", linewidth=1.6)
    pca_sub = kmeans_sweep_df[kmeans_sweep_df["space_key"] == "PCA_Compact"].sort_values("k")
    if not pca_sub.empty:
        k2_row = pca_sub[pca_sub["k"] == 2]
        if not k2_row.empty:
            ax1.annotate(
                f"k=2 tách cụm cực đoan\n(Sil={k2_row['silhouette'].iloc[0]:.3f}, ARI={k2_row['ari'].iloc[0]:.3f})",
                xy=(2, k2_row["silhouette"].iloc[0]),
                xytext=(2.55, k2_row["silhouette"].iloc[0] - 0.04),
                fontsize=8.2,
                fontweight="bold",
                color="#991B1B",
                arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.0},
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEE2E2", "edgecolor": "#DC2626", "alpha": 0.92},
            )
    ax1.set_xticks(sorted(kmeans_sweep_df["k"].unique()))
    ax1.set_xlabel("Số cụm (k)", fontsize=10.5)
    ax1.set_ylabel("Silhouette Score (càng cao càng tốt)", fontsize=10.5)
    ax1.set_title("Độ đo nội tại Silhouette (Gốc vs. PCA)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel 3: Đối chiếu nhãn thực tế (ARI, NMI, Purity) giữa Full Scaled vs. PCA gọn
    ax2 = axes[2]
    full_sub = kmeans_sweep_df[kmeans_sweep_df["space_key"] == "Full_Scaled"].sort_values("k")
    if not pca_sub.empty:
        ax2.plot(pca_sub["k"], pca_sub["ari"], color="#DC2626", marker="D", linewidth=2.1, label="PCA gọn – ARI")
        ax2.plot(pca_sub["k"], pca_sub["nmi"], color="#2563EB", marker="s", linewidth=2.1, label="PCA gọn – NMI")
        ax2.plot(pca_sub["k"], pca_sub["purity"], color="#059669", marker="^", linewidth=2.1, label="PCA gọn – Purity")
    if not full_sub.empty:
        ax2.plot(full_sub["k"], full_sub["ari"], color="#DC2626", marker="o", linestyle="--", alpha=0.65, linewidth=1.6, label="Gốc 81D – ARI")
        ax2.plot(full_sub["k"], full_sub["purity"], color="#059669", marker="o", linestyle="--", alpha=0.65, linewidth=1.6, label="Gốc 81D – Purity")
    ax2.axvline(selected_k, color="#D97706", linestyle=":", linewidth=1.6)
    if not pca_sub.empty:
        k3_row = pca_sub[pca_sub["k"] == selected_k]
        if not k3_row.empty:
            ax2.annotate(
                f"k={selected_k}: ARI tăng >4×\nPurity={k3_row['purity'].iloc[0]:.3f}",
                xy=(selected_k, k3_row["ari"].iloc[0]),
                xytext=(selected_k + 0.45, k3_row["ari"].iloc[0] + 0.14),
                fontsize=8.3,
                fontweight="bold",
                color="#92400E",
                arrowprops={"arrowstyle": "->", "color": "#D97706", "lw": 1.1},
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF3C7", "edgecolor": "#D97706", "alpha": 0.94},
            )
    ax2.set_xticks(sorted(kmeans_sweep_df["k"].unique()))
    ax2.set_xlabel("Số cụm (k)", fontsize=10.5)
    ax2.set_ylabel("Điểm đối chiếu nhãn thực tế (0 – 1)", fontsize=10.5)
    ax2.set_ylim(0.0, 0.95)
    ax2.set_title("Tương ứng nhãn thực tế (ARI, NMI, Purity)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="center right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Mục 2.3 – Khảo Sát Chọn Số Cụm k Cho K-Means: Elbow, Silhouette & Đối Chiếu Nhãn (Gốc vs. PCA)",
        fontsize=13.2,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_dbscan_kdistance(
    kdist_pca_curves: dict[int, np.ndarray],
    kdist_full_curves: dict[int, np.ndarray],
    pca_dim: int,
    full_dim: int,
    selected_eps: float,
    selected_min_samples: int,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ biểu đồ k-distance chọn `eps` trên PCA và minh chứng lời nguyền số chiều trên 81D."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    colors = ["#2563EB", "#059669", "#DC2626", "#7C3AED"]

    # Panel trái: k-distance trên không gian PCA gọn
    ax0 = axes[0]
    for idx, (k_val, dists) in enumerate(sorted(kdist_pca_curves.items())):
        n_pts = len(dists)
        pct_axis = np.linspace(0.0, 100.0, n_pts)
        lw = 2.4 if k_val == selected_min_samples else 1.7
        ls = "-" if k_val == selected_min_samples else "--"
        ax0.plot(
            pct_axis,
            dists,
            color=colors[idx % len(colors)],
            linewidth=lw,
            linestyle=ls,
            label=f"min_samples = {k_val} (k-NN distance)",
        )

    ax0.axhline(selected_eps, color="#D97706", linestyle="--", linewidth=1.8, label=f"Ngưỡng chọn eps = {selected_eps:.1f}")
    if selected_min_samples in kdist_pca_curves:
        d_sel = kdist_pca_curves[selected_min_samples]
        knee_pct = float(np.mean(d_sel <= selected_eps) * 100.0)
        ax0.axvline(knee_pct, color="#D97706", linestyle=":", linewidth=1.2)
        ax0.scatter([knee_pct], [selected_eps], color="#D97706", s=70, zorder=6)
        ax0.annotate(
            f"Vùng khuỷu tay (P{knee_pct:.1f})\neps = {selected_eps:.1f}, ms = {selected_min_samples}",
            xy=(knee_pct, selected_eps),
            xytext=(max(knee_pct - 42, 12), selected_eps + 1.55),
            fontsize=8.8,
            fontweight="bold",
            color="#92400E",
            arrowprops={"arrowstyle": "->", "color": "#D97706", "lw": 1.2},
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF3C7", "edgecolor": "#D97706", "alpha": 0.94},
        )

    max_y_pca = float(np.quantile(kdist_pca_curves[selected_min_samples], 0.99)) * 1.25
    ax0.set_xlim(0, 100.5)
    ax0.set_ylim(0, max(max_y_pca, selected_eps * 2.4))
    ax0.set_xlabel("Phân vị mẫu sắp xếp tăng dần (%)", fontsize=10.5)
    ax0.set_ylabel("Khoảng cách Euclid tới láng giềng thứ k", fontsize=10.5)
    ax0.set_title(f"Biểu đồ k-distance trên PCA {pca_dim}D (Chọn eps cho DBSCAN)", fontsize=11.5, fontweight="bold", pad=10)
    ax0.legend(loc="upper left", fontsize=8.8, frameon=True)

    # Panel phải: Đối chứng lời nguyền số chiều (PCA gọn vs. không gian gốc 81D)
    ax1 = axes[1]
    for idx, (k_val, dists) in enumerate(sorted(kdist_full_curves.items())):
        pct_axis = np.linspace(0.0, 100.0, len(dists))
        ax1.plot(
            pct_axis,
            dists,
            color="#0F172A" if idx == 0 else "#7C3AED",
            linewidth=2.1,
            linestyle="-" if k_val == selected_min_samples else "--",
            label=f"Gốc {full_dim}D (min_samples = {k_val})",
        )
    if selected_min_samples in kdist_pca_curves:
        d_pca = kdist_pca_curves[selected_min_samples]
        ax1.plot(
            np.linspace(0.0, 100.0, len(d_pca)),
            d_pca,
            color="#DC2626",
            linewidth=2.2,
            label=f"PCA {pca_dim}D (min_samples = {selected_min_samples})",
        )
    ax1.axhline(2.5, color="#64748B", linestyle=":", linewidth=1.4, label="eps = 2.5 (trên 81D làm >83% mẫu thành nhiễu)")
    ref_full_k = selected_min_samples if selected_min_samples in kdist_full_curves else max(kdist_full_curves)
    max_y_full = float(np.quantile(kdist_full_curves[ref_full_k], 0.99)) * 1.15
    ax1.set_xlim(0, 100.5)
    ax1.set_ylim(0, max(max_y_full, 12.0))
    ax1.set_xlabel("Phân vị mẫu sắp xếp tăng dần (%)", fontsize=10.5)
    ax1.set_ylabel("Khoảng cách Euclid tới láng giềng thứ k", fontsize=10.5)
    ax1.set_title(f"Minh chứng Lời nguyền số chiều: Gốc {full_dim}D vs. PCA {pca_dim}D", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=8.6, frameon=True)

    fig.suptitle(
        "Mục 2.3 – Phân Tích Đường Cong k-Distance Chọn Siêu Tham Số DBSCAN & Hiệu Quả Giảm Chiều PCA",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_clustering_2d_color_shape(
    Z_pca_2d: pd.DataFrame,
    Z_tsne_2d: pd.DataFrame,
    cluster_labels: np.ndarray,
    y_true: np.ndarray,
    full_cluster_labels: np.ndarray,
    full_y_true: np.ndarray,
    pca_evr_2d: np.ndarray,
    title_prefix: str,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ phân tán 2D (PCA 2D & t-SNE 2D) phân biệt đồng thời MÀU SẮC (cụm) và HÌNH DẠNG (nhãn thực tế)."""
    _configure_style()
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.4))

    c_arr = np.asarray(cluster_labels, dtype=int)
    y_arr = np.asarray(y_true, dtype=int)
    full_c = np.asarray(full_cluster_labels, dtype=int)
    full_y = np.asarray(full_y_true, dtype=int)

    unique_clusters = sorted(set(full_c.tolist()), key=lambda c: (c == -1, c))
    base_palette = ["#2563EB", "#F59E0B", "#059669", "#7C3AED", "#06B6D4", "#EC4899"]

    cluster_colors: dict[int, str] = {}
    color_idx = 0
    for cid in unique_clusters:
        if cid == -1:
            cluster_colors[cid] = "#DC2626"
        else:
            # Nếu là K-Means có cụm nhỏ mang >95% phishing thì ưu tiên màu đỏ nổi bật
            phish_rate = float(full_y[full_c == cid].mean()) if (full_c == cid).any() else 0.0
            if -1 not in unique_clusters and phish_rate >= 0.95 and "#DC2626" not in cluster_colors.values():
                cluster_colors[cid] = "#DC2626"
            else:
                cluster_colors[cid] = base_palette[color_idx % len(base_palette)]
                color_idx += 1

    # Quy ước hình dạng điểm (marker shape) cho nhãn thực tế
    marker_specs = [
        (0, "o", "Legitimate (0) – Hình tròn (○)"),
        (1, "^", "Phishing (1) – Hình tam giác (△)"),
    ]

    panels = [
        (
            axes[0],
            Z_pca_2d,
            f"Không gian PCA 2D (tuyến tính)\nPC1 ({pca_evr_2d[0] * 100:.1f}%) vs. PC2 ({pca_evr_2d[1] * 100:.1f}%)",
            f"PC1 ({pca_evr_2d[0] * 100:.1f}%)",
            f"PC2 ({pca_evr_2d[1] * 100:.1f}%)",
            True,
        ),
        (
            axes[1],
            Z_tsne_2d,
            "Không gian t-SNE 2D (phi tuyến)\nBảo tồn cấu trúc lân cận cục bộ",
            "t-SNE 1",
            "t-SNE 2",
            False,
        ),
    ]

    for ax, Z_df, title, xlabel, ylabel, clip_robust in panels:
        x_vals = Z_df.iloc[:, 0].values
        y_vals = Z_df.iloc[:, 1].values

        # Vẽ theo thứ tự: cụm lớn trước, cụm nhỏ & điểm nhiễu (-1) vẽ sau (zorder cao) để không bị che khuất
        draw_order = sorted(
            unique_clusters,
            key=lambda c: (c == -1, -int((full_c == c).sum())),
        )
        for cid in draw_order:
            color = cluster_colors[cid]
            is_noise = cid == -1
            is_small = int((full_c == cid).sum()) < 0.05 * len(full_c)
            for y_val, marker, _ in marker_specs:
                mask = (c_arr == cid) & (y_arr == y_val)
                if not mask.any():
                    continue
                size = 34 if (is_noise or is_small) else 22
                alpha = 0.85 if (is_noise or is_small) else 0.52
                edgecolor = "#0F172A" if (is_noise or is_small) else "white"
                lw = 0.45 if (is_noise or is_small) else 0.25
                zorder = 5 if is_noise else (4 if is_small else 2)
                ax.scatter(
                    x_vals[mask],
                    y_vals[mask],
                    c=color,
                    marker=marker,
                    s=size,
                    alpha=alpha,
                    edgecolors=edgecolor,
                    linewidths=lw,
                    zorder=zorder,
                    rasterized=True,
                )

        if clip_robust:
            ax.set_xlim(_robust_limits(x_vals, 0.008, 0.992, pad=0.07))
            ax.set_ylim(_robust_limits(y_vals, 0.008, 0.992, pad=0.07))
        ax.set_title(title, fontsize=11.3, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, fontsize=10.2)
        ax.set_ylabel(ylabel, fontsize=10.2)

    # Chú giải kép rõ ràng: (1) Màu sắc = Cụm, (2) Hình dạng = Nhãn thực tế
    cluster_handles = []
    for cid in unique_clusters:
        n_full = int((full_c == cid).sum())
        phish_pct = float(full_y[full_c == cid].mean() * 100.0) if n_full > 0 else 0.0
        cname = "Noise / Ngoại lai (-1)" if cid == -1 else f"Cụm {cid}"
        cluster_handles.append(
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor=cluster_colors[cid],
                markeredgecolor="#0F172A",
                markeredgewidth=0.6,
                markersize=9,
                label=f"{cname} (n={n_full:,} | {phish_pct:.1f}% Phish)",
            )
        )

    shape_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="w",
            markerfacecolor="#475569",
            markeredgecolor="#0F172A",
            markeredgewidth=0.7,
            markersize=9,
            label=label_txt,
        )
        for _, marker, label_txt in marker_specs
    ]

    leg1 = fig.legend(
        handles=cluster_handles,
        title="Màu sắc = Cụm phân hoạch (thống kê toàn bộ 11.429 mẫu)",
        title_fontsize=9.2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=min(len(cluster_handles), 3),
        fontsize=8.8,
        frameon=True,
    )
    fig.add_artist(leg1)
    fig.legend(
        handles=shape_handles,
        title="Hình dạng điểm (Marker Shape) = Nhãn thực tế `status`",
        title_fontsize=9.2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=2,
        fontsize=9.2,
        frameon=True,
    )

    fig.suptitle(
        f"Mục 2.3 – Trực Quan Hóa Phân Cụm {title_prefix}\n"
        f"(Mã hóa kép: Màu sắc = Cụm & Hình dạng = Nhãn thực tế; hiển thị tập phân tầng {len(c_arr):,} mẫu)",
        fontsize=12.8,
        fontweight="bold",
        y=1.035,
    )
    fig.tight_layout(rect=[0, 0.065, 1, 0.855])
    save_figure(fig, out_path, dpi=dpi)


def plot_cluster_composition_and_noise(
    cluster_distribution_df: pd.DataFrame,
    noise_profile_df: pd.DataFrame,
    pca_dim: int,
    selected_k: int,
    selected_eps: float,
    selected_min_samples: int,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ tỷ lệ Legitimate/Phishing trong từng cụm và hồ sơ đặc trưng URL nhiễu DBSCAN (-1)."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel trái: 100% stacked bar phân bố Legitimate vs. Phishing cho K-Means (PCA k=3) và DBSCAN (PCA)
    ax0 = axes[0]
    km_label = f"K-Means (k={selected_k})"
    db_label = f"DBSCAN (eps={selected_eps}, ms={selected_min_samples})"
    pca_space = f"PCA {pca_dim}D"

    km_df = cluster_distribution_df[
        (cluster_distribution_df["model"] == km_label)
        & (cluster_distribution_df["feature_space"] == pca_space)
    ].copy()
    db_df = cluster_distribution_df[
        (cluster_distribution_df["model"] == db_label)
        & (cluster_distribution_df["feature_space"] == pca_space)
    ].copy()

    rows_plot: list[tuple[str, float, float, int]] = []
    for _, r in km_df.iterrows():
        rows_plot.append(
            (f"K-Means | {r['cluster_label']} (n={int(r['n_samples']):,})", float(r["legitimate_pct"]), float(r["phishing_pct"]), int(r["n_samples"]))
        )
    for _, r in db_df.iterrows():
        rows_plot.append(
            (f"DBSCAN | {r['cluster_label']} (n={int(r['n_samples']):,})", float(r["legitimate_pct"]), float(r["phishing_pct"]), int(r["n_samples"]))
        )

    rows_plot = rows_plot[::-1]
    y_labels = [item[0] for item in rows_plot]
    legit_vals = np.array([item[1] for item in rows_plot])
    phish_vals = np.array([item[2] for item in rows_plot])
    y_pos = np.arange(len(rows_plot))

    ax0.barh(y_pos, legit_vals, color=COLOR_LEGITIMATE, height=0.64, edgecolor="#1E293B", linewidth=0.5, label="Legitimate (0)")
    ax0.barh(y_pos, phish_vals, left=legit_vals, color=COLOR_PHISHING, height=0.64, edgecolor="#1E293B", linewidth=0.5, label="Phishing (1)")

    for idx, (lg, ph) in enumerate(zip(legit_vals, phish_vals)):
        if lg >= 14.0:
            ax0.text(lg / 2.0, idx, f"{lg:.1f}%", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        if ph >= 14.0:
            ax0.text(lg + ph / 2.0, idx, f"{ph:.1f}%", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")

    # Đường phân tách giữa khối K-Means và khối DBSCAN
    n_db = len(db_df)
    if 0 < n_db < len(rows_plot):
        ax0.axhline(n_db - 0.5, color="#0F172A", linestyle="--", linewidth=1.2)

    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(y_labels, fontsize=9.0)
    ax0.set_xlim(0, 100)
    ax0.set_xlabel("Tỷ lệ phân bố nhãn thực tế trong từng cụm (%)", fontsize=10.2)
    ax0.set_title(f"Phân bố Legitimate vs. Phishing theo cụm (trên PCA {pca_dim}D)", fontsize=11.5, fontweight="bold", pad=10)
    ax0.grid(axis="y", visible=False)
    ax0.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9.5, frameon=True)

    # Panel phải: Top 10 đặc trưng làm nổi bật URL nhiễu/ngoại lai DBSCAN (cluster == -1)
    ax1 = axes[1]
    top_noise = noise_profile_df.head(10).iloc[::-1].copy()
    bar_colors = [GROUP_COLORS.get(g, COLOR_NEUTRAL) for g in top_noise["group"]]
    feat_labels = [f"{r['feature']} [{r['group']}]" for _, r in top_noise.iterrows()]
    shifts = top_noise["z_shift_noise_minus_core"].values

    bars = ax1.barh(feat_labels, shifts, color=bar_colors, height=0.66, edgecolor="#1E293B", linewidth=0.5)
    ax1.axvline(0.0, color="#0F172A", linewidth=1.0)
    for bar, val in zip(bars, shifts):
        offset = 0.06 if val >= 0 else -0.06
        ha = "left" if val >= 0 else "right"
        ax1.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.2f}σ",
            va="center",
            ha=ha,
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
        )

    xmin = min(float(shifts.min()) - 0.55, -0.4)
    xmax = max(float(shifts.max()) + 0.65, 1.5)
    ax1.set_xlim(xmin, xmax)
    ax1.set_xlabel("Độ lệch trung bình chuẩn hóa Δz (Noise − Cụm lõi)", fontsize=10.2)
    ax1.set_title("Top 10 đặc trưng phân biệt URL Ngoại lai DBSCAN (Cluster -1)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", visible=False)

    from matplotlib.patches import Patch

    grp_handles = [
        Patch(facecolor=GROUP_COLORS["URL"], edgecolor="#1E293B", label="URL"),
        Patch(facecolor=GROUP_COLORS["HTML"], edgecolor="#1E293B", label="HTML/DOM"),
        Patch(facecolor=GROUP_COLORS["External"], edgecolor="#1E293B", label="External"),
    ]
    ax1.legend(handles=grp_handles, loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9.2, frameon=True)

    fig.suptitle(
        "Mục 2.3 – Mối Quan Hệ Cụm Với Nhãn Thực Tế & Phân Tích Đặc Thù Nhóm URL Bất Thường (Cluster -1)",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


# ---------------------------------------------------------------------------
# Biểu đồ Mục 2.4(a, b) – Phân loại Nhóm 2: Logistic Regression (Thành viên 2)
# ---------------------------------------------------------------------------

def plot_group2_logreg_confusion_matrices(
    eval_results: list,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ 04 ma trận nhầm lẫn của Logistic Regression (Full L2, Full L1 Sparse, PCA 90%, URL-Only)."""
    _configure_style()
    n_models = len(eval_results)
    fig, axes = plt.subplots(1, n_models, figsize=(4.3 * n_models, 4.7))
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
                    fontsize=10.0,
                    fontweight="bold",
                    color=txt_color,
                )

        m = res.metrics_row
        short_space = {
            "Full_Raw_Scaled": "Full 81D",
            "URL_Only_Scaled": "URL-Only 55D",
            "PCA_90pct": "PCA 90% (52D)",
            "FactorAnalysis_1_3": "FA 1/3 (27D)",
        }.get(res.feature_space, res.feature_space)
        title_line1 = f"{res.model_name.replace('LogReg ', '')}\n[{short_space}]"
        title_line2 = f"F1={m['val_f1']:.3f} | Rec={m['val_recall']:.3f} | FPR={m['val_fpr']:.3f}"
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names, fontsize=9.0)
        ax.set_yticklabels(class_names, fontsize=9.0)
        ax.set_xlabel("Nhãn dự đoán", fontsize=9.8)
        ax.set_ylabel("Nhãn thực tế", fontsize=9.8)
        ax.set_title(f"{title_line1}\n{title_line2}", fontsize=9.8, fontweight="bold", pad=10)
        ax.grid(False)

    fig.suptitle(
        "Mục 2.4(b) – Ma Trận Nhầm Lẫn Logistic Regression Qua Các Không Gian Đặc Trưng (Validation 4:1)",
        fontsize=13.0,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group2_logreg_roc_pr_prob(
    roc_data: list[tuple[str, np.ndarray, np.ndarray, float]],
    pr_data: list[tuple[str, np.ndarray, np.ndarray, float]],
    y_true: np.ndarray,
    y_prob_primary: np.ndarray,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ 3 biểu đồ: Đường cong ROC-AUC, Đường cong Precision-Recall và Phân phối xác suất P(y=1|x)."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))

    palette = [
        ("#DC2626", "-", 2.4),
        ("#D97706", "--", 2.0),
        ("#2563EB", "-.", 2.0),
        ("#059669", ":", 2.1),
        ("#7C3AED", "-", 1.9),
    ]

    # Panel 1: ROC Curve & AUC
    ax0 = axes[0]
    for idx, (label, fpr, tpr, auc_val) in enumerate(roc_data):
        color, ls, lw = palette[idx % len(palette)]
        ax0.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC={auc_val:.4f})")
    ax0.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.1, label="Ngẫu nhiên (AUC=0.50)")
    ax0.set_xlim(-0.01, 1.01)
    ax0.set_ylim(-0.01, 1.02)
    ax0.set_xlabel("False Positive Rate (FPR – Chặn nhầm web sạch)", fontsize=10.0)
    ax0.set_ylabel("True Positive Rate (Recall – Bắt trúng Phishing)", fontsize=10.0)
    ax0.set_title("Đường cong ROC & Diện tích AUC", fontsize=11.5, fontweight="bold", pad=10)
    ax0.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel 2: Precision-Recall Curve & Average Precision
    ax1 = axes[1]
    for idx, (label, rec, prec, ap_val) in enumerate(pr_data):
        color, ls, lw = palette[idx % len(palette)]
        ax1.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AP={ap_val:.4f})")
    baseline = float(np.mean(y_true))
    ax1.axhline(baseline, color="#94A3B8", linestyle="--", linewidth=1.1, label=f"Baseline ({baseline:.2f})")
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(0.45, 1.02)
    ax1.set_xlabel("Recall (Độ phủ bắt trúng Phishing)", fontsize=10.0)
    ax1.set_ylabel("Precision (Độ chính xác cảnh báo Phishing)", fontsize=10.0)
    ax1.set_title("Đường cong Precision – Recall (PR-AUC)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True)

    # Panel 3: Phân phối xác suất dự đoán P(y=1 | x) cho Full 81D L2 Tuned
    ax2 = axes[2]
    bins = np.linspace(0.0, 1.0, 31)
    prob_legit = y_prob_primary[y_true == 0]
    prob_phish = y_prob_primary[y_true == 1]

    ax2.hist(
        prob_legit,
        bins=bins,
        color=COLOR_LEGITIMATE,
        alpha=0.58,
        edgecolor="#1E3A8A",
        linewidth=0.5,
        label=f"Thực tế Legitimate (n={len(prob_legit):,})",
    )
    ax2.hist(
        prob_phish,
        bins=bins,
        color=COLOR_PHISHING,
        alpha=0.55,
        edgecolor="#991B1B",
        linewidth=0.5,
        label=f"Thực tế Phishing (n={len(prob_phish):,})",
    )
    ax2.axvline(0.5, color="#0F172A", linestyle="--", linewidth=1.8, label="Ngưỡng quyết định τ = 0.50")

    fp_count = int((prob_legit >= 0.5).sum())
    fn_count = int((prob_phish < 0.5).sum())
    ymax = max(ax2.get_ylim()[1], 100.0)
    ax2.annotate(
        f"Vùng giao thoa lỗi\nFP={fp_count} | FN={fn_count}",
        xy=(0.50, ymax * 0.14),
        xytext=(0.24, ymax * 0.52),
        fontsize=8.6,
        fontweight="bold",
        color="#0F172A",
        arrowprops={"arrowstyle": "->", "color": "#0F172A", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF3C7", "edgecolor": "#D97706", "alpha": 0.94},
    )
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xlabel("Xác suất dự đoán P(y = phishing | x)", fontsize=10.0)
    ax2.set_ylabel("Số lượng trang web (tập Validation)", fontsize=10.0)
    ax2.set_title("Phân phối xác suất dự đoán (Full 81D – L2)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Mục 2.4(b) – Đánh Giá Tương Quan Dự Đoán – Thực Tế Của Logistic Regression (Tập Validation 4:1)",
        fontsize=13.2,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group2_logreg_regularization(
    reg_sweep_df: pd.DataFrame,
    best_c_l2: float,
    compact_c_l1: float,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ đối chứng Regularization L2 vs. L1 theo hệ số C: Train/Val F1 và độ thưa đặc trưng L1."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4))

    l2_df = reg_sweep_df[reg_sweep_df["penalty"] == "L2"].sort_values("C")
    l1_df = reg_sweep_df[reg_sweep_df["penalty"] == "L1"].sort_values("C")

    # Panel trái: Train vs. Val F1 theo C (thang log)
    ax0 = axes[0]
    ax0.plot(l2_df["C"], l2_df["train_f1"], color=COLOR_LEGITIMATE, marker="o", linestyle="--", linewidth=1.8, label="L2 – Train F1")
    ax0.plot(l2_df["C"], l2_df["val_f1"], color=COLOR_LEGITIMATE, marker="o", linestyle="-", linewidth=2.3, label="L2 – Val F1")
    ax0.plot(l1_df["C"], l1_df["train_f1"], color=COLOR_PHISHING, marker="s", linestyle="--", linewidth=1.8, label="L1 – Train F1")
    ax0.plot(l1_df["C"], l1_df["val_f1"], color=COLOR_PHISHING, marker="s", linestyle="-", linewidth=2.3, label="L1 – Val F1")

    ax0.axvline(best_c_l2, color="#059669", linestyle=":", linewidth=1.6)
    best_row = l2_df[np.isclose(l2_df["C"], best_c_l2)].iloc[0]
    ax0.annotate(
        f"Tối ưu L2: C={best_c_l2:g}\nVal F1={best_row['val_f1']:.4f}\nGap={best_row['overfit_gap_f1']:+.4f}",
        xy=(best_c_l2, best_row["val_f1"]),
        xytext=(best_c_l2 * 3.5, best_row["val_f1"] - 0.048),
        fontsize=8.6,
        fontweight="bold",
        color="#065F46",
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#DCFCE7", "edgecolor": "#059669", "alpha": 0.94},
    )

    ax0.set_xscale("log")
    ax0.set_xlabel("Hệ số hiệu chỉnh C = 1/λ (thang log; C nhỏ = phạt mạnh)", fontsize=10.2)
    ax0.set_ylabel("F1-score (Train vs. Validation)", fontsize=10.2)
    ax0.set_ylim(0.84, 0.965)
    ax0.set_title("Chẩn đoán Underfit / Overfit theo C (L2 vs. L1)", fontsize=11.5, fontweight="bold", pad=10)
    ax0.legend(loc="lower right", fontsize=8.6, frameon=True, ncol=2)

    # Panel phải: Khả năng chọn lọc đặc trưng thưa (Sparsity) của L1 vs. L2 và Val ROC-AUC
    ax1 = axes[1]
    c_vals = l1_df["C"].values
    x_pos = np.arange(len(c_vals))
    w = 0.36
    bars_l1 = ax1.bar(
        x_pos - w / 2,
        l1_df["n_nonzero_coefs"].values,
        width=w,
        color="#F59E0B",
        edgecolor="#1E293B",
        linewidth=0.6,
        label="L1 – Số đặc trưng giữ lại (w_j ≠ 0)",
    )
    ax1.bar(
        x_pos + w / 2,
        l2_df["n_nonzero_coefs"].values,
        width=w,
        color="#93C5FD",
        edgecolor="#1E3A8A",
        linewidth=0.6,
        label="L2 – Số đặc trưng giữ lại (luôn 81/81)",
    )

    for bar, nnz, sp_pct in zip(bars_l1, l1_df["n_nonzero_coefs"].values, l1_df["sparsity_pct"].values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.5,
            f"{int(nnz)}\n(-{sp_pct:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#92400E",
        )

    ax1_twin = ax1.twinx()
    ax1_twin.plot(
        x_pos,
        l1_df["val_roc_auc"].values,
        color=COLOR_PHISHING,
        marker="D",
        linewidth=2.2,
        label="L1 – Validation ROC-AUC",
    )
    ax1_twin.set_ylabel("Validation ROC-AUC (L1)", fontsize=10.2, color=COLOR_PHISHING)
    ax1_twin.tick_params(axis="y", labelcolor=COLOR_PHISHING)
    ax1_twin.set_ylim(0.88, 0.992)
    ax1_twin.grid(False)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{c:g}" for c in c_vals], fontsize=9.5)
    ax1.set_xlabel("Hệ số hiệu chỉnh C", fontsize=10.2)
    ax1.set_ylabel("Số đặc trưng khác 0 (trên tổng 81 đặc trưng)", fontsize=10.2)
    ax1.set_ylim(0, 108)
    ax1.grid(axis="x", visible=False)
    ax1.set_title("Khả năng tạo mô hình thưa (Sparsity) của L1 vs. L2", fontsize=11.5, fontweight="bold", pad=10)

    # Gộp legend 2 trục gọn gàng
    h1, l1_lbl = ax1.get_legend_handles_labels()
    h2, l2_lbl = ax1_twin.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1_lbl + l2_lbl, loc="lower right", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Mục 2.4(a) – Phân Tích Regularization (L2 vs. L1) & Chọn Lọc Đặc Trưng Thưa Của Logistic Regression",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group2_logreg_coefficients(
    coefficients_df: pd.DataFrame,
    out_path: Path,
    top_n_each: int = 12,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ Top hệ số trọng số w_j dương nhất (Phishing) và âm nhất (Legitimate) của Logistic Regression."""
    _configure_style()
    top_pos = coefficients_df.sort_values("coef_l2", ascending=False).head(top_n_each)
    top_neg = coefficients_df.sort_values("coef_l2", ascending=True).head(top_n_each)
    combined = pd.concat([top_neg.iloc[::-1], top_pos.iloc[::-1]], ignore_index=True)

    fig, ax = plt.subplots(figsize=(11.8, 8.2))
    colors = [COLOR_PHISHING if w > 0 else COLOR_LEGITIMATE for w in combined["coef_l2"]]
    labels = [
        f"{r['feature']}  [{r['group']}]" + (" ★" if bool(r["kept_by_l1_compact"]) else "")
        for _, r in combined.iterrows()
    ]

    bars = ax.barh(labels, combined["coef_l2"], color=colors, height=0.72, edgecolor="#1E293B", linewidth=0.45)
    ax.axvline(0.0, color="#0F172A", linewidth=1.1)

    for bar, w_val in zip(bars, combined["coef_l2"]):
        offset = 0.04 if w_val >= 0 else -0.04
        ha = "left" if w_val >= 0 else "right"
        ax.text(
            w_val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{w_val:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
        )

    xmin = float(combined["coef_l2"].min()) - 0.45
    xmax = float(combined["coef_l2"].max()) + 0.45
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("Hệ số trọng số chuẩn hóa w_j (Log-Odds trên 1 độ lệch chuẩn)", fontsize=10.5)
    ax.set_title(
        f"Mục 2.4(b) – Top {top_n_each} Trọng Số w_j Dương Nhất (Phishing) & Âm Nhất (Legitimate)\n"
        "(Logistic Regression L2 trên không gian chuẩn hóa 81D; dấu ★ = được L1 C=0.1 giữ lại)",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", visible=False)

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=COLOR_PHISHING, edgecolor="#1E293B", label="w_j > 0: Đẩy mạnh xác suất Phishing (1)"),
        Patch(facecolor=COLOR_LEGITIMATE, edgecolor="#1E293B", label="w_j < 0: Đặc trưng của trang Legitimate (0)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9.0, frameon=True)

    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group2_logreg_length_sensitivity(
    length_sensitivity_df: pd.DataFrame,
    error_profile_df: pd.DataFrame,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ độ ổn định theo khoảng `length_url` (Full 81D vs. URL-Only) và hồ sơ lỗi FP vs. FN."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel trái: So sánh F1 & FPR theo 5 khoảng độ dài URL (Full 81D vs. URL-Only 55D)
    ax0 = axes[0]
    full_df = length_sensitivity_df[length_sensitivity_df["model_space"].str.contains("Full")].reset_index(drop=True)
    url_df = length_sensitivity_df[length_sensitivity_df["model_space"].str.contains("URL-Only")].reset_index(drop=True)

    x_pos = np.arange(len(full_df))
    x_labels = [
        f"{r['length_bin']} ký tự\n(n={int(r['n_samples'])}, {r['phishing_pct']:.0f}% P)"
        for _, r in full_df.iterrows()
    ]

    ax0.plot(x_pos, full_df["f1"], color=COLOR_LEGITIMATE, marker="o", linewidth=2.3, label="Full 81D – F1-score")
    ax0.plot(x_pos, full_df["recall"], color="#059669", marker="^", linestyle="--", linewidth=1.8, label="Full 81D – Recall")
    ax0.plot(x_pos, url_df["f1"], color=COLOR_PHISHING, marker="s", linewidth=2.3, label="URL-Only 55D – F1-score")
    ax0.plot(x_pos, url_df["recall"], color="#D97706", marker="D", linestyle="--", linewidth=1.8, label="URL-Only 55D – Recall")

    for i in range(len(full_df)):
        f1_full = float(full_df["f1"].iloc[i])
        rec_full = float(full_df["recall"].iloc[i])
        dy_full = -0.026 if rec_full > f1_full + 0.005 else 0.016
        va_full = "top" if dy_full < 0 else "bottom"
        ax0.text(i, f1_full + dy_full, f"{f1_full:.2f}", ha="center", va=va_full, fontsize=8.3, fontweight="bold", color="#1E3A8A")
        f1_url = float(url_df["f1"].iloc[i])
        ax0.text(i, f1_url - 0.030, f"{f1_url:.2f}", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#991B1B")

    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(x_labels, fontsize=8.8)
    ax0.set_ylim(0.55, 1.04)
    ax0.set_ylabel("F1-score / Recall", fontsize=10.2)
    ax0.set_title("Độ ổn định theo khoảng độ dài URL: Full (81D) vs. URL-Only (55D)", fontsize=11.3, fontweight="bold", pad=10)
    ax0.legend(loc="lower right", fontsize=8.4, frameon=True, ncol=2)

    # Panel phải: So sánh chỉ số đặc trưng giữa TP, TN, FP và FN (giải thích nguyên nhân lỗi)
    ax1 = axes[1]
    outcomes = error_profile_df["outcome"].tolist()
    short_names = [o.split(" ")[0] + "\n(" + str(int(c)) + ")" for o, c in zip(outcomes, error_profile_df["count"])]
    metrics_compare = [
        ("mean_page_rank", "PageRank TB (0–10)", "#2563EB"),
        ("mean_google_index", "Google Index TB (0–1)", "#059669"),
        ("mean_phish_hints", "Phish Hints TB", "#DC2626"),
    ]
    x_o = np.arange(len(outcomes))
    bar_w = 0.25
    for idx, (col, lbl, color) in enumerate(metrics_compare):
        vals = error_profile_df[col].values.astype(float)
        # Chuẩn hóa về [0, 1] theo max của từng chỉ số để hiển thị trực quan cùng thang, ghi giá trị thực lên đầu cột
        scale = max(float(np.nanmax(vals)), 1e-6)
        bars = ax1.bar(
            x_o + (idx - 1) * bar_w,
            vals / scale,
            width=bar_w,
            color=color,
            alpha=0.88,
            edgecolor="#1E293B",
            linewidth=0.5,
            label=lbl,
        )
        for bar, raw_v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.025,
                f"{raw_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#0F172A",
            )

    ax1.set_xticks(x_o)
    ax1.set_xticklabels(short_names, fontsize=9.2)
    ax1.set_ylim(0, 1.22)
    ax1.set_ylabel("Mức chuẩn hóa theo giá trị lớn nhất (số thực trên đầu cột)", fontsize=9.5)
    ax1.set_title("Hồ sơ đặc trưng các nhóm TN / FP / FN / TP (Full 81D – L2)", fontsize=11.3, fontweight="bold", pad=10)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper center", fontsize=8.0, frameon=True, ncol=2)

    fig.suptitle(
        "Mục 2.4(a, b) – Phân Tích Độ Nhạy Theo Độ Dài URL & Nguyên Nhân Lỗi False Positive / False Negative",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)
