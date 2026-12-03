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


# ---------------------------------------------------------------------------
# Biểu đồ Mục 2.4(a, b) – Phân loại Nhóm 3: SVM Kernel RBF & Linear (Thành viên 3)
# ---------------------------------------------------------------------------

def plot_group3_svm_confusion_matrices(
    eval_results: list,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ 04 ma trận nhầm lẫn của SVM (Full RBF Tuned, Full Linear, PCA 90% RBF, URL-Only RBF)."""
    _configure_style()
    n_models = len(eval_results)
    fig, axes = plt.subplots(1, n_models, figsize=(4.35 * n_models, 4.8))
    if n_models == 1:
        axes = [axes]

    class_names = ["Legitimate (0)", "Phishing (1)"]
    short_space_map = {
        "Full_Raw_Scaled": "Full 81D",
        "URL_Only_Scaled": "URL-Only 55D",
        "PCA_90pct": "PCA 90% (52D)",
        "FactorAnalysis_1_3": "FA 1/3 (27D)",
    }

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
        sp_lbl = short_space_map.get(res.feature_space, res.feature_space)
        compact_name = res.model_name.replace("SVM ", "").replace(" – Tuned", "")
        sv_info = f"SV={int(m['n_support_vectors']):,}" if m.get("kernel") == "RBF" else "w·x+b (O(d))"
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names, fontsize=9.0)
        ax.set_yticklabels(class_names, fontsize=9.0)
        ax.set_xlabel("Nhãn dự đoán", fontsize=9.8)
        ax.set_ylabel("Nhãn thực tế", fontsize=9.8)
        ax.set_title(
            f"{compact_name} [{sp_lbl}]\n"
            f"F1={m['val_f1']:.3f} | Rec={m['val_recall']:.3f} | FPR={m['val_fpr']:.3f} | {sv_info}",
            fontsize=9.2,
            fontweight="bold",
            pad=10,
        )
        ax.grid(False)

    fig.suptitle(
        "Mục 2.4(b) – Ma Trận Nhầm Lẫn SVM (RBF vs. Linear & Các Không Gian Đặc Trưng – Validation 4:1)",
        fontsize=13.0,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group3_svm_roc_pr_curves(
    roc_data: list[tuple[str, np.ndarray, np.ndarray, float]],
    pr_data: list[tuple[str, np.ndarray, np.ndarray, float]],
    y_true: np.ndarray,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ song song Đường cong ROC-AUC và Đường cong Precision-Recall (tính từ `decision_function`)."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.8))

    palette = [
        ("#DC2626", "-", 2.5),
        ("#F97316", "--", 2.0),
        ("#64748B", "-.", 2.0),
        ("#2563EB", "-", 2.1),
        ("#059669", ":", 2.2),
        ("#7C3AED", "--", 2.0),
    ]

    # Panel trái: ROC Curve
    ax0 = axes[0]
    for idx, (label, fpr, tpr, auc_val) in enumerate(roc_data):
        color, ls, lw = palette[idx % len(palette)]
        ax0.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC={auc_val:.4f})")
    ax0.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.1, label="Ngẫu nhiên (AUC=0.5000)")
    ax0.set_xlim(-0.01, 1.01)
    ax0.set_ylim(-0.01, 1.02)
    ax0.set_xlabel("False Positive Rate (FPR – Tỷ lệ chặn nhầm trang hợp pháp)", fontsize=10.2)
    ax0.set_ylabel("True Positive Rate (Recall – Tỷ lệ bắt trúng Phishing)", fontsize=10.2)
    ax0.set_title("Đường cong ROC & Diện tích AUC (từ decision_function)", fontsize=11.6, fontweight="bold", pad=10)
    ax0.legend(loc="lower right", fontsize=8.3, frameon=True)

    # Panel phải: Precision-Recall Curve
    ax1 = axes[1]
    for idx, (label, rec, prec, ap_val) in enumerate(pr_data):
        color, ls, lw = palette[idx % len(palette)]
        ax1.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AP={ap_val:.4f})")
    baseline = float(np.mean(y_true))
    ax1.axhline(baseline, color="#94A3B8", linestyle="--", linewidth=1.1, label=f"Baseline ngẫu nhiên ({baseline:.2f})")
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(0.45, 1.02)
    ax1.set_xlabel("Recall (Độ phủ bắt trúng Phishing)", fontsize=10.2)
    ax1.set_ylabel("Precision (Độ chính xác cảnh báo Phishing)", fontsize=10.2)
    ax1.set_title("Đường cong Precision – Recall (PR-AUC / AP)", fontsize=11.6, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Mục 2.4(b) – Đường Cong ROC-AUC & Precision-Recall Của Nhóm 3 (SVM RBF vs. Linear – Validation 4:1)",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group3_svm_decision_margin(
    y_true: np.ndarray,
    scores_rbf_full: np.ndarray,
    scores_linear_full: np.ndarray,
    scores_rbf_url: np.ndarray,
    best_c: float,
    best_gamma_label: str,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ phân phối giá trị hàm quyết định `decision_function(X)` tách theo 2 lớp thực tế để thấy rõ biên phân tách (margin)."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.4))

    panels = [
        (
            axes[0],
            scores_rbf_full,
            f"SVM RBF Tuned (C={best_c:g}, γ={best_gamma_label})\nFull 81D (URL + HTML + External)",
        ),
        (
            axes[1],
            scores_linear_full,
            "SVM Linear (C=1)\nFull 81D (Đối chứng siêu phẳng tuyến tính)",
        ),
        (
            axes[2],
            scores_rbf_url,
            f"SVM RBF Tuned (C={best_c:g}, γ={best_gamma_label})\nURL-Only 55D (Phát hiện sớm)",
        ),
    ]

    for ax, scores, title in panels:
        lo, hi = np.quantile(scores, [0.005, 0.995])
        bound = max(abs(lo), abs(hi), 2.5)
        bound = min(bound, 6.5)
        scores_clip = np.clip(scores, -bound, bound)

        s_legit = scores_clip[y_true == 0]
        s_phish = scores_clip[y_true == 1]
        bins = np.linspace(-bound, bound, 39)

        # Vùng lề mềm (Soft-Margin Band): -1 <= f(x) <= +1
        ax.axvspan(-1.0, 1.0, color="#FEF3C7", alpha=0.55, zorder=0, label="Vùng biên mềm |f(x)| ≤ 1")
        ax.hist(
            s_legit,
            bins=bins,
            color=COLOR_LEGITIMATE,
            alpha=0.58,
            edgecolor="#1E3A8A",
            linewidth=0.45,
            label=f"Legitimate (0) [μ={np.mean(scores[y_true == 0]):+.2f}]",
        )
        ax.hist(
            s_phish,
            bins=bins,
            color=COLOR_PHISHING,
            alpha=0.54,
            edgecolor="#991B1B",
            linewidth=0.45,
            label=f"Phishing (1) [μ={np.mean(scores[y_true == 1]):+.2f}]",
        )

        ax.axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.8, label="Siêu phẳng f(x) = 0")
        ax.axvline(-1.0, color="#B45309", linestyle=":", linewidth=1.3)
        ax.axvline(1.0, color="#B45309", linestyle=":", linewidth=1.3)

        in_margin_pct = float(np.mean(np.abs(scores) <= 1.0) * 100.0)
        fp_cnt = int(np.sum((y_true == 0) & (scores >= 0.0)))
        fn_cnt = int(np.sum((y_true == 1) & (scores < 0.0)))

        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.32)
        ax.text(
            0.03,
            0.95,
            f"Trong biên |f(x)|≤1: {in_margin_pct:.1f}%\nFP = {fp_cnt} | FN = {fn_cnt}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.4,
            fontweight="bold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#94A3B8", "alpha": 0.92},
        )

        ax.set_xlim(-bound, bound)
        ax.set_xlabel("Giá trị hàm quyết định f(x) = decision_function(x)", fontsize=9.8)
        ax.set_ylabel("Số lượng trang web (Validation)", fontsize=9.8)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.suptitle(
        "Mục 2.4(b) – Phân Phối Hàm Quyết Định decision_function(X) & Biên Phân Tách (Margin) Của SVM (Validation 4:1)",
        fontsize=13.0,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group3_svm_c_gamma_regularization(
    c_gamma_sweep_df: pd.DataFrame,
    best_c: float,
    best_gamma_label: str,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ Heatmap (Val F1 & Overfit Gap) và Line Chart (Train–Val F1 & %SV/Độ trễ) theo (C, gamma)."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6))

    c_vals = sorted(c_gamma_sweep_df["C"].unique().tolist())
    # Giữ đúng thứ tự gamma tăng dần theo gamma_effective (0.01 -> scale -> 0.1)
    gamma_order = (
        c_gamma_sweep_df[["gamma_param", "gamma_effective"]]
        .drop_duplicates()
        .sort_values("gamma_effective")
        ["gamma_param"]
        .tolist()
    )
    gamma_display = {
        g: (
            f"scale (~{c_gamma_sweep_df.loc[c_gamma_sweep_df['gamma_param'] == g, 'gamma_effective'].iloc[0]:.4f})"
            if g == "scale"
            else str(g)
        )
        for g in gamma_order
    }

    piv_val_f1 = c_gamma_sweep_df.pivot(index="gamma_param", columns="C", values="val_f1").reindex(index=gamma_order, columns=c_vals)
    piv_gap = c_gamma_sweep_df.pivot(index="gamma_param", columns="C", values="overfit_gap_f1").reindex(index=gamma_order, columns=c_vals)
    piv_tr_f1 = c_gamma_sweep_df.pivot(index="gamma_param", columns="C", values="train_f1").reindex(index=gamma_order, columns=c_vals)

    # Panel (0, 0): Heatmap Validation F1-score theo (gamma, C)
    ax00 = axes[0, 0]
    mat_val = piv_val_f1.values.astype(float)
    im0 = ax00.imshow(mat_val, cmap="YlGnBu", aspect="auto", vmin=max(float(np.nanmin(mat_val)) - 0.01, 0.85), vmax=min(float(np.nanmax(mat_val)) + 0.005, 1.0))
    for i, g in enumerate(gamma_order):
        for j, c in enumerate(c_vals):
            v = mat_val[i, j]
            tr_v = float(piv_tr_f1.iloc[i, j])
            is_best = (g == best_gamma_label) and np.isclose(c, best_c)
            txt_color = "white" if v >= (float(np.nanmin(mat_val)) + float(np.nanmax(mat_val))) / 2.0 else "#0F172A"
            star = " ★" if is_best else ""
            ax00.text(
                j,
                i,
                f"Val={v:.4f}{star}\n(Tr={tr_v:.4f})",
                ha="center",
                va="center",
                fontsize=8.8,
                fontweight="bold" if is_best else "normal",
                color=txt_color,
            )
            if is_best:
                rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#F59E0B", linewidth=2.6)
                ax00.add_patch(rect)

    ax00.set_xticks(range(len(c_vals)))
    ax00.set_xticklabels([f"C={c:g}" for c in c_vals], fontsize=9.5)
    ax00.set_yticks(range(len(gamma_order)))
    ax00.set_yticklabels([gamma_display[g] for g in gamma_order], fontsize=9.3)
    ax00.set_xlabel("Hệ số phạt sai lề C (C lớn = phạt nặng, ít hiệu chỉnh)", fontsize=9.8)
    ax00.set_ylabel("Tham số độ rộng hạt nhân γ (gamma)", fontsize=9.8)
    ax00.set_title("Heatmap Validation F1-score theo (γ, C) – ★ Tối ưu", fontsize=11.3, fontweight="bold", pad=10)
    ax00.grid(False)
    fig.colorbar(im0, ax=ax00, fraction=0.046, pad=0.04, label="Validation F1")

    # Panel (0, 1): Heatmap Overfit Gap (Train F1 − Val F1) theo (gamma, C)
    ax01 = axes[0, 1]
    mat_gap = piv_gap.values.astype(float)
    im1 = ax01.imshow(mat_gap, cmap="OrRd", aspect="auto", vmin=0.0, vmax=max(float(np.nanmax(mat_gap)), 0.08))
    piv_regime = c_gamma_sweep_df.pivot(index="gamma_param", columns="C", values="diagnosis_regime").reindex(index=gamma_order, columns=c_vals)
    for i, g in enumerate(gamma_order):
        for j, c in enumerate(c_vals):
            gv = mat_gap[i, j]
            reg_short = str(piv_regime.iloc[i, j]).split(" (")[0]
            txt_color = "white" if gv > max(float(np.nanmax(mat_gap)), 0.08) * 0.55 else "#0F172A"
            ax01.text(
                j,
                i,
                f"{gv:+.4f}\n[{reg_short}]",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=txt_color,
            )

    ax01.set_xticks(range(len(c_vals)))
    ax01.set_xticklabels([f"C={c:g}" for c in c_vals], fontsize=9.5)
    ax01.set_yticks(range(len(gamma_order)))
    ax01.set_yticklabels([gamma_display[g] for g in gamma_order], fontsize=9.3)
    ax01.set_xlabel("Hệ số phạt sai lề C", fontsize=9.8)
    ax01.set_ylabel("Tham số hạt nhân γ (gamma)", fontsize=9.8)
    ax01.set_title("Heatmap Khoảng cách Overfit (Train F1 − Val F1) & Phân vùng", fontsize=11.3, fontweight="bold", pad=10)
    ax01.grid(False)
    fig.colorbar(im1, ax=ax01, fraction=0.046, pad=0.04, label="Train F1 − Val F1")

    # Panel (1, 0): Line chart Train F1 vs. Val F1 theo C cho từng mức gamma
    ax10 = axes[1, 0]
    gamma_colors = ["#2563EB", "#059669", "#DC2626", "#7C3AED"]
    gamma_markers = ["o", "s", "^", "D"]
    for idx, g in enumerate(gamma_order):
        sub = c_gamma_sweep_df[c_gamma_sweep_df["gamma_param"] == g].sort_values("C")
        col = gamma_colors[idx % len(gamma_colors)]
        mk = gamma_markers[idx % len(gamma_markers)]
        lbl_g = f"γ={g}"
        ax10.plot(sub["C"], sub["train_f1"], color=col, marker=mk, linestyle="--", linewidth=1.7, alpha=0.82, label=f"{lbl_g} – Train F1")
        ax10.plot(sub["C"], sub["val_f1"], color=col, marker=mk, linestyle="-", linewidth=2.3, label=f"{lbl_g} – Val F1")

    best_row = c_gamma_sweep_df[
        (c_gamma_sweep_df["gamma_param"] == best_gamma_label) & (np.isclose(c_gamma_sweep_df["C"], best_c))
    ].iloc[0]
    ax10.scatter([best_c], [best_row["val_f1"]], color="#F59E0B", edgecolor="#0F172A", s=140, marker="*", zorder=7)
    ax10.annotate(
        f"Vùng tối ưu: C={best_c:g}, γ={best_gamma_label}\nVal F1={best_row['val_f1']:.4f} | Gap={best_row['overfit_gap_f1']:+.4f}",
        xy=(best_c, best_row["val_f1"]),
        xytext=(max(best_c * 0.14, 0.12), best_row["val_f1"] - 0.068),
        fontsize=8.5,
        fontweight="bold",
        color="#065F46",
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#DCFCE7", "edgecolor": "#059669", "alpha": 0.94},
    )

    ax10.set_xscale("log")
    ax10.set_xticks(c_vals)
    ax10.set_xticklabels([f"{c:g}" for c in c_vals], fontsize=9.5)
    ax10.set_xlabel("Hệ số hiệu chỉnh C (thang log)", fontsize=9.8)
    ax10.set_ylabel("F1-score (Train nét đứt vs. Validation nét liền)", fontsize=9.8)
    ax10.set_ylim(min(float(c_gamma_sweep_df["val_f1"].min()) - 0.025, 0.82), 1.018)
    ax10.set_title("Đường cong học Train vs. Val F1: Vùng Underfit – Tối ưu – Overfit", fontsize=11.3, fontweight="bold", pad=10)
    ax10.legend(loc="lower right", fontsize=7.9, frameon=True, ncol=2)

    # Panel (1, 1): Tỷ lệ Support Vectors (%SV) và Tốc độ suy luận (µs/URL) theo (C, gamma)
    ax11 = axes[1, 1]
    ax11_twin = ax11.twinx()
    for idx, g in enumerate(gamma_order):
        sub = c_gamma_sweep_df[c_gamma_sweep_df["gamma_param"] == g].sort_values("C")
        col = gamma_colors[idx % len(gamma_colors)]
        mk = gamma_markers[idx % len(gamma_markers)]
        ax11.plot(sub["C"], sub["sv_ratio_pct"], color=col, marker=mk, linestyle="-", linewidth=2.2, label=f"γ={g} – %SV trên tập Train")
        ax11_twin.plot(sub["C"], sub["infer_us_per_url"], color=col, marker=mk, linestyle=":", linewidth=1.7, alpha=0.8, label=f"γ={g} – Độ trễ (µs/URL)")

    ax11.set_xscale("log")
    ax11.set_xticks(c_vals)
    ax11.set_xticklabels([f"{c:g}" for c in c_vals], fontsize=9.5)
    ax11.set_xlabel("Hệ số hiệu chỉnh C (thang log)", fontsize=9.8)
    ax11.set_ylabel("Tỷ lệ Support Vectors (% mẫu Train)", fontsize=9.8)
    ax11_twin.set_ylabel("Thời gian suy luận trung bình (µs / URL)", fontsize=9.8, color="#475569")
    ax11_twin.grid(False)
    ax11.set_title("Liên hệ độ phức tạp Support Vectors (%SV) & Độ trễ suy luận", fontsize=11.3, fontweight="bold", pad=10)

    h1, l1 = ax11.get_legend_handles_labels()
    h2, l2 = ax11_twin.get_legend_handles_labels()
    ax11.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, frameon=True, ncol=2)

    fig.suptitle(
        "Mục 2.4(a) – Chẩn Đoán Overfitting & Regularization Của SVM RBF Theo Siêu Tham Số (C, γ) – Full 81D (4:1)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_group3_svm_deployment_tradeoff(
    deployment_tradeoff_df: pd.DataFrame,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """So sánh hiệu năng & chi phí suy luận giữa SVM RBF vs. SVM Linear trên 4 không gian đặc trưng (URL-Only vs. Full/PCA/FA)."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.5))

    space_order = ["Full_Raw_Scaled", "PCA_90pct", "FactorAnalysis_1_3", "URL_Only_Scaled"]
    space_labels = [
        "Full 81D\n(Tường lửa sâu)",
        "PCA 90%\n(52D)",
        "Factor Analysis\n(27D – 1/3 chiều)",
        "URL-Only 55D\n(Phát hiện sớm)",
    ]

    rbf_df = (
        deployment_tradeoff_df[deployment_tradeoff_df["kernel"] == "RBF"]
        .set_index("feature_space")
        .reindex(space_order)
        .reset_index()
    )
    lin_df = (
        deployment_tradeoff_df[deployment_tradeoff_df["kernel"] == "LINEAR"]
        .set_index("feature_space")
        .reindex(space_order)
        .reset_index()
    )

    x = np.arange(len(space_order))
    w = 0.34

    # Panel trái: So sánh Validation F1 & ROC-AUC (RBF vs. Linear)
    ax0 = axes[0]
    b_rbf = ax0.bar(x - w / 2, rbf_df["val_f1"], width=w, color=COLOR_PHISHING, alpha=0.90, edgecolor="#1E293B", linewidth=0.6, label="SVM RBF (Tuned) – Val F1")
    b_lin = ax0.bar(x + w / 2, lin_df["val_f1"], width=w, color=COLOR_LEGITIMATE, alpha=0.88, edgecolor="#1E293B", linewidth=0.6, label="SVM Linear (C=1) – Val F1")

    for bars, color_txt in [(b_rbf, "#991B1B"), (b_lin, "#1E3A8A")]:
        for bar in bars:
            h = bar.get_height()
            ax0.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.004,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=color_txt,
            )

    ax0.plot(x - w / 2, rbf_df["val_roc_auc"], color="#7F1D1D", marker="D", markersize=5.5, linestyle="--", linewidth=1.6, label="SVM RBF – Val ROC-AUC")
    ax0.plot(x + w / 2, lin_df["val_roc_auc"], color="#1D4ED8", marker="o", markersize=5.0, linestyle=":", linewidth=1.6, label="SVM Linear – Val ROC-AUC")

    ax0.set_xticks(x)
    ax0.set_xticklabels(space_labels, fontsize=9.2)
    ax0.set_ylim(0.80, 1.025)
    ax0.set_ylabel("F1-score / ROC-AUC (Validation 4:1)", fontsize=10.0)
    ax0.set_title("Hiệu quả Kernel phi tuyến (RBF vs. Linear) qua 4 không gian đặc trưng", fontsize=11.3, fontweight="bold", pad=10)
    ax0.grid(axis="x", visible=False)
    ax0.legend(loc="lower left", fontsize=8.3, frameon=True, ncol=2)

    # Panel phải: Số lượng Support Vectors & Độ trễ suy luận (µs / URL) – dùng thang log để thấy rõ chênh lệch 2-3 bậc độ lớn
    ax1 = axes[1]
    b_sv_rbf = ax1.bar(x - w / 2, rbf_df["infer_us_per_url"], width=w, color="#F59E0B", edgecolor="#1E293B", linewidth=0.6, label="SVM RBF – Độ trễ suy luận (µs/URL, O(n_SV·d))")
    b_sv_lin = ax1.bar(x + w / 2, lin_df["infer_us_per_url"].clip(lower=0.1), width=w, color="#60A5FA", edgecolor="#1E293B", linewidth=0.6, label="SVM Linear – Độ trễ suy luận (µs/URL, O(d))")

    ax1.set_yscale("log")
    for bar, n_sv in zip(b_sv_rbf, rbf_df["n_support_vectors"]):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h * 1.18,
            f"{h:.1f} µs\n({int(n_sv):,} SV)",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color="#92400E",
        )
    for bar, raw_h in zip(b_sv_lin, lin_df["infer_us_per_url"]):
        h = max(bar.get_height(), 0.1)
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h * 1.25,
            f"{raw_h:.2f} µs\n(w·x+b)",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color="#1E3A8A",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(space_labels, fontsize=9.2)
    ymax_lat = max(float(deployment_tradeoff_df["infer_us_per_url"].max()), 50.0)
    ax1.set_ylim(0.05, ymax_lat * 18.0)
    ax1.set_ylabel("Thời gian suy luận trung bình (µs / URL – thang log)", fontsize=9.8)
    ax1.set_title("Độ trễ suy luận & Số lượng Support Vectors (Chi phí triển khai)", fontsize=11.3, fontweight="bold", pad=10)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper left", fontsize=8.1, frameon=True)

    fig.suptitle(
        "Mục 2.4(a, b) – Đánh Đổi Độ Chính Xác & Tốc Độ Suy Luận Của SVM Khi Triển Khai Trình Duyệt / Tường Lửa",
        fontsize=13.0,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


# ---------------------------------------------------------------------------
# Biểu đồ Mục 2.4(c) – Hồi quy hàm quyết định SVM RBF (Ridge vs. K-NN, Full vs. PCA 1/3)
# ---------------------------------------------------------------------------

def plot_regression_bridge_scatter(
    primary_evals: dict,
    y_val_class: np.ndarray,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ lưới 2x2 Scatter `Predicted Score vs. Actual SVM Decision Score` kèm đường chuẩn y = x."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 11.4))

    panels = [
        (axes[0, 0], "ridge__Full_Raw_Scaled", "Ridge Regression – Dữ liệu gốc chuẩn hóa (81D)"),
        (axes[0, 1], "ridge__PCA_1_3_Dim", "Ridge Regression – PCA giảm còn 1/3 chiều (27D)"),
        (axes[1, 0], "knn_regressor__Full_Raw_Scaled", "K-NN Regressor – Dữ liệu gốc chuẩn hóa (81D)"),
        (axes[1, 1], "knn_regressor__PCA_1_3_Dim", "K-NN Regressor – PCA giảm còn 1/3 chiều (27D)"),
    ]

    legit_mask = (y_val_class == 0)
    phish_mask = (y_val_class == 1)

    # Khung nhìn chung P0.5–P99.5 giúp đối chiếu công bằng giữa 4 biểu đồ (tránh 1-2 điểm ngoại lai làm méo trục)
    all_actual = primary_evals["ridge__Full_Raw_Scaled"].y_test_true
    lo_a, hi_a = np.quantile(all_actual, [0.004, 0.996])
    bound = max(abs(lo_a), abs(hi_a), 3.5)
    bound = min(bound, 5.2)

    for ax, key, title in panels:
        ev = primary_evals[key]
        y_act = np.clip(ev.y_test_true, -bound, bound)
        y_prd = np.clip(ev.y_test_pred, -bound, bound)
        m = ev.metrics_row

        ax.scatter(
            y_act[legit_mask],
            y_prd[legit_mask],
            c=COLOR_LEGITIMATE,
            s=12,
            alpha=0.42,
            edgecolors="none",
            label="Thực tế: Legitimate (0)",
            rasterized=True,
        )
        ax.scatter(
            y_act[phish_mask],
            y_prd[phish_mask],
            c=COLOR_PHISHING,
            s=12,
            alpha=0.42,
            edgecolors="none",
            label="Thực tế: Phishing (1)",
            rasterized=True,
        )

        # Đường chuẩn y = x và trục quyết định x = 0, y = 0
        ax.plot([-bound, bound], [-bound, bound], color="#0F172A", linestyle="--", linewidth=1.7, label="Đường chuẩn y = x")
        ax.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.1)
        ax.axvline(0.0, color="#64748B", linestyle=":", linewidth=1.1)

        ax.text(
            0.03,
            0.96,
            f"Test R² = {m['test_r2']:.4f}\n"
            f"RMSE = {m['test_rmse']:.4f} | MAE = {m['test_mae']:.4f}\n"
            f"Khớp dấu SVM: {m['sign_agreement_svm_pct']:.2f}% (F1={m['implied_cls_f1']:.3f})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#94A3B8", "alpha": 0.94},
        )

        ax.set_xlim(-bound, bound)
        ax.set_ylim(-bound, bound)
        ax.set_xlabel("Giá trị hàm quyết định thực tế f_SVM(x) (Validation 4:1)", fontsize=9.8)
        ax.set_ylabel("Giá trị dự đoán ŷ_score từ mô hình hồi quy", fontsize=9.8)
        ax.set_title(title, fontsize=11.3, fontweight="bold", pad=10)
        ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Mục 2.4(c) – Đối Chiếu Predicted Score vs. Actual SVM RBF Decision Score (Full 81D vs. PCA 1/3 Chiều – Split 4:1)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_regression_bridge_residuals(
    primary_evals: dict,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ phân tích phần dư (Residual Scatter vs. Predicted & Phân phối Histogram phần dư) cho Ridge và K-NN."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2))

    ridge_full = primary_evals["ridge__Full_Raw_Scaled"]
    ridge_pca = primary_evals["ridge__PCA_1_3_Dim"]
    knn_full = primary_evals["knn_regressor__Full_Raw_Scaled"]
    knn_pca = primary_evals["knn_regressor__PCA_1_3_Dim"]

    # Hàng trên: Residual Plot (e = y_actual - y_pred theo y_pred) cho Full 81D vs. PCA 27D
    top_specs = [
        (axes[0, 0], ridge_full, ridge_pca, "Residual Plot – Ridge Regression (Tuyến tính L2)"),
        (axes[0, 1], knn_full, knn_pca, "Residual Plot – K-NN Regressor (Phi tuyến lân cận)"),
    ]
    for ax, ev_full, ev_pca, title in top_specs:
        x_lo, x_hi = np.quantile(ev_full.y_test_pred, [0.005, 0.995])
        y_lo, y_hi = np.quantile(np.concatenate([ev_full.residuals_test, ev_pca.residuals_test]), [0.005, 0.995])
        y_lim = max(abs(y_lo), abs(y_hi), 2.5)
        y_lim = min(y_lim, 4.5)

        ax.scatter(
            np.clip(ev_full.y_test_pred, x_lo - 0.5, x_hi + 0.5),
            np.clip(ev_full.residuals_test, -y_lim, y_lim),
            c=COLOR_LEGITIMATE,
            s=11,
            alpha=0.38,
            edgecolors="none",
            label=f"Full 81D (RMSE={ev_full.metrics_row['test_rmse']:.3f})",
            rasterized=True,
        )
        ax.scatter(
            np.clip(ev_pca.y_test_pred, x_lo - 0.5, x_hi + 0.5),
            np.clip(ev_pca.residuals_test, -y_lim, y_lim),
            c=COLOR_PHISHING,
            s=11,
            alpha=0.34,
            edgecolors="none",
            label=f"PCA 1/3 – 27D (RMSE={ev_pca.metrics_row['test_rmse']:.3f})",
            rasterized=True,
        )
        ax.axhline(0.0, color="#0F172A", linestyle="--", linewidth=1.6, label="Phần dư e = 0")
        std_f = float(np.std(ev_full.residuals_test))
        ax.axhline(2.0 * std_f, color="#D97706", linestyle=":", linewidth=1.2, label=f"±2σ Full (±{2.0 * std_f:.2f})")
        ax.axhline(-2.0 * std_f, color="#D97706", linestyle=":", linewidth=1.2)

        ax.set_ylim(-y_lim, y_lim)
        ax.set_xlabel("Giá trị dự đoán ŷ_score", fontsize=9.8)
        ax.set_ylabel("Phần dư e = f_SVM(x) − ŷ_score", fontsize=9.8)
        ax.set_title(title, fontsize=11.4, fontweight="bold", pad=10)
        ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    # Hàng dưới: Biểu đồ phân phối phần dư (Histogram) so sánh Full 81D vs. PCA 27D
    bot_specs = [
        (axes[1, 0], ridge_full, ridge_pca, "Phân phối phần dư – Ridge Regression"),
        (axes[1, 1], knn_full, knn_pca, "Phân phối phần dư – K-NN Regressor"),
    ]
    for ax, ev_full, ev_pca, title in bot_specs:
        r_full = ev_full.residuals_test
        r_pca = ev_pca.residuals_test
        q_lo, q_hi = np.quantile(np.concatenate([r_full, r_pca]), [0.005, 0.995])
        b = min(max(abs(q_lo), abs(q_hi), 2.0), 3.8)
        bins = np.linspace(-b, b, 39)

        ax.hist(
            np.clip(r_full, -b, b),
            bins=bins,
            density=True,
            color=COLOR_LEGITIMATE,
            alpha=0.52,
            edgecolor="#1E3A8A",
            linewidth=0.5,
            label=f"Full 81D [μ={np.mean(r_full):+.3f}, σ={np.std(r_full):.3f}, MAE={ev_full.metrics_row['test_mae']:.3f}]",
        )
        ax.hist(
            np.clip(r_pca, -b, b),
            bins=bins,
            density=True,
            color=COLOR_PHISHING,
            alpha=0.45,
            edgecolor="#991B1B",
            linewidth=0.5,
            label=f"PCA 27D [μ={np.mean(r_pca):+.3f}, σ={np.std(r_pca):.3f}, MAE={ev_pca.metrics_row['test_mae']:.3f}]",
        )
        ax.axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.6)
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.28)
        ax.set_xlim(-b, b)
        ax.set_xlabel("Phần dư e = f_SVM(x) − ŷ_score", fontsize=9.8)
        ax.set_ylabel("Mật độ xác suất (Density)", fontsize=9.8)
        ax.set_title(title, fontsize=11.4, fontweight="bold", pad=10)
        ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Mục 2.4(c) – Phân Tích Phần Dư (Residual Plot & Phân Phối Sai Số) Trên Tập Validation 4:1",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_regression_bridge_comparison(
    results_df: pd.DataFrame,
    hyperparam_sweep_df: pd.DataFrame,
    k_one_third: int,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """So sánh RMSE, R² qua 3 tỷ lệ chia (4:1, 7:3, 6:4) và độ nhạy siêu tham số (Ridge alpha, K-NN k) giữa Full 81D vs. PCA 1/3."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6))

    split_order = ["split_4_1", "split_7_3", "split_6_4"]
    split_labels = ["4:1 (80% – 20%)", "7:3 (70% – 30%)", "6:4 (60% – 40%)"]

    series_spec = [
        ("ridge", "Full_Raw_Scaled", "Ridge – Full 81D", "#2563EB"),
        ("ridge", "PCA_1_3_Dim", f"Ridge – PCA 1/3 ({k_one_third}D)", "#93C5FD"),
        ("knn_regressor", "Full_Raw_Scaled", "K-NN – Full 81D", "#DC2626"),
        ("knn_regressor", "PCA_1_3_Dim", f"K-NN – PCA 1/3 ({k_one_third}D)", "#FCA5A5"),
    ]

    x = np.arange(len(split_order))
    w = 0.19

    # Panel (0, 0): Grouped Bar Chart Test RMSE (thấp hơn là tốt hơn)
    ax00 = axes[0, 0]
    for idx, (mkey, sp_name, label, color) in enumerate(series_spec):
        sub = (
            results_df[(results_df["model_key"] == mkey) & (results_df["feature_space"] == sp_name)]
            .set_index("split_name")
            .reindex(split_order)
        )
        vals = sub["test_rmse"].values.astype(float)
        bars = ax00.bar(x + (idx - 1.5) * w, vals, width=w, color=color, edgecolor="#1E293B", linewidth=0.55, label=label)
        for bar, v in zip(bars, vals):
            ax00.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.015,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#0F172A",
            )
    ymax_rmse = float(results_df["test_rmse"].max())
    ax00.set_xticks(x)
    ax00.set_xticklabels(split_labels, fontsize=9.4)
    ax00.set_ylim(0, ymax_rmse * 1.28)
    ax00.set_ylabel("Test RMSE (thấp hơn = xấp xỉ chính xác hơn)", fontsize=9.8)
    ax00.set_title("So sánh Test RMSE: Full 81D vs. PCA 1/3 qua 3 tỷ lệ chia", fontsize=11.3, fontweight="bold", pad=10)
    ax00.grid(axis="x", visible=False)
    ax00.legend(loc="upper right", fontsize=8.0, frameon=True, ncol=2)

    # Panel (0, 1): Grouped Bar Chart Test R² (cao hơn là tốt hơn)
    ax01 = axes[0, 1]
    for idx, (mkey, sp_name, label, color) in enumerate(series_spec):
        sub = (
            results_df[(results_df["model_key"] == mkey) & (results_df["feature_space"] == sp_name)]
            .set_index("split_name")
            .reindex(split_order)
        )
        vals = sub["test_r2"].values.astype(float)
        bars = ax01.bar(x + (idx - 1.5) * w, vals, width=w, color=color, edgecolor="#1E293B", linewidth=0.55, label=label)
        for bar, v in zip(bars, vals):
            ax01.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#0F172A",
            )
    ax01.set_xticks(x)
    ax01.set_xticklabels(split_labels, fontsize=9.4)
    ax01.set_ylim(0.50, 1.12)
    ax01.set_ylabel("Test R² (hệ số xác định – gần 1.0 càng tốt)", fontsize=9.8)
    ax01.set_title("So sánh Test R²: Full 81D vs. PCA 1/3 qua 3 tỷ lệ chia", fontsize=11.3, fontweight="bold", pad=10)
    ax01.grid(axis="x", visible=False)
    ax01.legend(loc="upper right", fontsize=8.0, frameon=True, ncol=2)

    # Panel (1, 0): Khảo sát Ridge Regression theo alpha (Full 81D vs. PCA 27D)
    ax10 = axes[1, 0]
    r_full = hyperparam_sweep_df[(hyperparam_sweep_df["sweep_family"] == "Ridge") & (hyperparam_sweep_df["feature_space"] == "Full_Raw_Scaled")].sort_values("param_value")
    r_pca = hyperparam_sweep_df[(hyperparam_sweep_df["sweep_family"] == "Ridge") & (hyperparam_sweep_df["feature_space"] == "PCA_1_3_Dim")].sort_values("param_value")

    ax10.plot(r_full["param_value"], r_full["train_r2"], color=COLOR_LEGITIMATE, marker="o", linestyle="--", linewidth=1.7, alpha=0.8, label="Full 81D – Train R²")
    ax10.plot(r_full["param_value"], r_full["test_r2"], color=COLOR_LEGITIMATE, marker="o", linestyle="-", linewidth=2.3, label="Full 81D – Test R²")
    ax10.plot(r_pca["param_value"], r_pca["train_r2"], color=COLOR_PHISHING, marker="s", linestyle="--", linewidth=1.7, alpha=0.8, label=f"PCA {k_one_third}D – Train R²")
    ax10.plot(r_pca["param_value"], r_pca["test_r2"], color=COLOR_PHISHING, marker="s", linestyle="-", linewidth=2.3, label=f"PCA {k_one_third}D – Test R²")

    ax10.set_xscale("log")
    ax10.set_xlabel("Hệ số phạt L2 của Ridge (alpha – thang log)", fontsize=9.8)
    ax10.set_ylabel("Hệ số xác định R² (Train vs. Test)", fontsize=9.8)
    r_min = float(min(r_full["test_r2"].min(), r_pca["test_r2"].min()))
    r_max = float(max(r_full["train_r2"].max(), r_pca["train_r2"].max()))
    ax10.set_ylim(max(r_min - 0.04, 0.50), min(r_max + 0.05, 1.0))
    ax10.set_title("Độ nhạy Ridge Regression theo L2 alpha (Full 81D vs. PCA 1/3)", fontsize=11.3, fontweight="bold", pad=10)
    ax10.legend(loc="lower left", fontsize=8.1, frameon=True, ncol=2)

    # Panel (1, 1): Khảo sát K-NN Regressor theo k (distance vs. uniform, Full 81D vs. PCA 27D)
    ax11 = axes[1, 1]
    k_full_d = hyperparam_sweep_df[(hyperparam_sweep_df["sweep_family"] == "KNN_distance") & (hyperparam_sweep_df["feature_space"] == "Full_Raw_Scaled")].sort_values("param_value")
    k_pca_d = hyperparam_sweep_df[(hyperparam_sweep_df["sweep_family"] == "KNN_distance") & (hyperparam_sweep_df["feature_space"] == "PCA_1_3_Dim")].sort_values("param_value")
    k_full_u = hyperparam_sweep_df[(hyperparam_sweep_df["sweep_family"] == "KNN_uniform") & (hyperparam_sweep_df["feature_space"] == "Full_Raw_Scaled")].sort_values("param_value")
    k_pca_u = hyperparam_sweep_df[(hyperparam_sweep_df["sweep_family"] == "KNN_uniform") & (hyperparam_sweep_df["feature_space"] == "PCA_1_3_Dim")].sort_values("param_value")

    ax11.plot(k_full_d["param_value"], k_full_d["test_r2"], color=COLOR_PHISHING, marker="o", linestyle="-", linewidth=2.3, label="Full 81D – Distance (Test R²)")
    ax11.plot(k_pca_d["param_value"], k_pca_d["test_r2"], color="#D97706", marker="s", linestyle="-", linewidth=2.3, label=f"PCA {k_one_third}D – Distance (Test R²)")
    ax11.plot(k_full_u["param_value"], k_full_u["test_r2"], color=COLOR_LEGITIMATE, marker="^", linestyle="--", linewidth=1.9, label="Full 81D – Uniform (Test R²)")
    ax11.plot(k_pca_u["param_value"], k_pca_u["test_r2"], color="#059669", marker="D", linestyle="--", linewidth=1.9, label=f"PCA {k_one_third}D – Uniform (Test R²)")

    ax11.set_xticks(k_full_d["param_value"].astype(int).tolist())
    ax11.set_xlabel("Số lân cận gần nhất (k)", fontsize=9.8)
    ax11.set_ylabel("Test R² (Validation 4:1)", fontsize=9.8)
    k_min = float(min(k_full_u["test_r2"].min(), k_pca_u["test_r2"].min()))
    k_max = float(max(k_full_d["test_r2"].max(), k_pca_d["test_r2"].max()))
    ax11.set_ylim(max(k_min - 0.04, 0.55), min(k_max + 0.04, 1.0))
    ax11.set_title("Độ nhạy K-NN Regressor theo số lân cận k & trọng số (Full vs. PCA 1/3)", fontsize=11.3, fontweight="bold", pad=10)
    ax11.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle(
        f"Mục 2.4(c) – So Sánh Hiệu Năng Hồi Quy Hàm Quyết Định SVM RBF: Dữ Liệu Gốc (81D) vs. PCA 1/3 Chiều ({k_one_third}D)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


# ---------------------------------------------------------------------------
# Biểu đồ Tổng Hợp Toàn Dự Án – Đối Sánh 04 Mô Hình Chủ Lực (Nhóm 1, 2, 3)
# ---------------------------------------------------------------------------

def plot_all_classifiers_f1_auc_comparison(
    summary_df: pd.DataFrame,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """So sánh tổng hợp F1-score, ROC-AUC, Overfit Gap và độ ổn định qua 3 tỷ lệ chia cho 4 mô hình chủ lực."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.2))

    model_order = [
        "Gaussian Naïve Bayes",
        "Decision Tree (Pruned)",
        "Logistic Regression (L2)",
        "SVM (Kernel RBF)",
    ]
    model_short = [
        "Gaussian NB\n(N1 – Sinh)",
        "Decision Tree\n(N1 – Phi tuyến)",
        "Logistic Reg L2\n(N2 – Tuyến tính)",
        "SVM Kernel RBF\n(N3 – Lề cực đại)",
    ]
    space_specs = [
        ("Full_Raw_Scaled", "Gốc Full (81D)", "#DC2626"),
        ("PCA_90pct", "PCA 90% (52D)", "#2563EB"),
        ("FactorAnalysis_1_3", "FA 1/3 (27D)", "#059669"),
        ("URL_Only_Scaled", "URL-Only (55D)", "#D97706"),
    ]

    df_4_1 = summary_df[summary_df["split_name"] == "split_4_1"].copy()
    x = np.arange(len(model_order))
    w = 0.19

    # Panel (0, 0): So sánh Validation F1-score (Gốc vs. Giảm chiều vs. URL-Only) trên 4:1
    ax00 = axes[0, 0]
    for idx, (sp_key, sp_lbl, col) in enumerate(space_specs):
        sub = df_4_1[df_4_1["feature_space"] == sp_key].set_index("model_canonical").reindex(model_order)
        vals = sub["val_f1"].values.astype(float)
        bars = ax00.bar(x + (idx - 1.5) * w, vals, width=w, color=col, alpha=0.90, edgecolor="#1E293B", linewidth=0.5, label=sp_lbl)
        for bar, v in zip(bars, vals):
            ax00.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.008,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#0F172A",
            )
    ax00.set_xticks(x)
    ax00.set_xticklabels(model_short, fontsize=9.0)
    ax00.set_ylim(0.55, 1.07)
    ax00.set_ylabel("Validation F1-score (Split 4:1)", fontsize=9.8)
    ax00.set_title("So sánh Validation F1-score: Dữ liệu gốc vs. Giảm chiều & URL-Only", fontsize=11.3, fontweight="bold", pad=10)
    ax00.grid(axis="x", visible=False)
    ax00.legend(loc="upper left", fontsize=8.1, frameon=True, ncol=2)

    # Panel (0, 1): So sánh Validation ROC-AUC (Gốc vs. Giảm chiều vs. URL-Only) trên 4:1
    ax01 = axes[0, 1]
    for idx, (sp_key, sp_lbl, col) in enumerate(space_specs):
        sub = df_4_1[df_4_1["feature_space"] == sp_key].set_index("model_canonical").reindex(model_order)
        vals = sub["val_roc_auc"].values.astype(float)
        bars = ax01.bar(x + (idx - 1.5) * w, vals, width=w, color=col, alpha=0.90, edgecolor="#1E293B", linewidth=0.5, label=sp_lbl)
        for bar, v in zip(bars, vals):
            ax01.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.004,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#0F172A",
            )
    ax01.set_xticks(x)
    ax01.set_xticklabels(model_short, fontsize=9.0)
    ax01.set_ylim(0.82, 1.045)
    ax01.set_ylabel("Validation ROC-AUC (Split 4:1)", fontsize=9.8)
    ax01.set_title("So sánh Validation ROC-AUC: Dữ liệu gốc vs. Giảm chiều & URL-Only", fontsize=11.3, fontweight="bold", pad=10)
    ax01.grid(axis="x", visible=False)
    ax01.legend(loc="upper left", fontsize=8.1, frameon=True, ncol=2)

    # Panel (1, 0): Đối chiếu Train F1 vs. Val F1 & Chênh lệch Overfit (Full 81D – 4:1)
    ax10 = axes[1, 0]
    full_4_1 = df_4_1[df_4_1["feature_space"] == "Full_Raw_Scaled"].set_index("model_canonical").reindex(model_order)
    w2 = 0.34
    b_tr = ax10.bar(x - w2 / 2, full_4_1["train_f1"], width=w2, color="#93C5FD", edgecolor="#1E3A8A", linewidth=0.7, label="Train F1-score")
    b_va = ax10.bar(x + w2 / 2, full_4_1["val_f1"], width=w2, color=COLOR_PHISHING, alpha=0.90, edgecolor="#7F1D1D", linewidth=0.7, label="Validation F1-score")

    for i, (tr_v, va_v, gap_v) in enumerate(zip(full_4_1["train_f1"], full_4_1["val_f1"], full_4_1["overfit_gap_f1"])):
        ax10.text(i - w2 / 2, tr_v + 0.008, f"{tr_v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E3A8A")
        ax10.text(i + w2 / 2, va_v + 0.008, f"{va_v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#991B1B")
        ax10.text(
            i,
            max(tr_v, va_v) + 0.042,
            f"Gap={gap_v:+.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FEF3C7", "edgecolor": "#D97706", "alpha": 0.92},
        )
    ax10.set_xticks(x)
    ax10.set_xticklabels(model_short, fontsize=9.0)
    ax10.set_ylim(0.55, 1.11)
    ax10.set_ylabel("F1-score (Train vs. Validation – Full 81D)", fontsize=9.8)
    ax10.set_title("Chẩn đoán Overfitting / Underfitting giữa 4 mô hình đã hiệu chỉnh (Full 81D)", fontsize=11.3, fontweight="bold", pad=10)
    ax10.grid(axis="x", visible=False)
    ax10.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel (1, 1): Độ ổn định Val F1 qua đủ 3 tỷ lệ chia (4:1, 7:3, 6:4) – Full 81D (nét liền) vs. PCA 90% (nét đứt)
    ax11 = axes[1, 1]
    split_order = ["split_4_1", "split_7_3", "split_6_4"]
    split_x = np.arange(len(split_order))
    split_labels = ["4:1 (80% – 20%)", "7:3 (70% – 30%)", "6:4 (60% – 40%)"]

    model_palette = {
        "Gaussian Naïve Bayes": ("#64748B", "v"),
        "Decision Tree (Pruned)": ("#059669", "^"),
        "Logistic Regression (L2)": ("#2563EB", "s"),
        "SVM (Kernel RBF)": ("#DC2626", "o"),
    }
    for m_name in model_order:
        col, mk = model_palette[m_name]
        short_lbl = m_name.replace(" (Pruned)", "").replace(" (L2)", "").replace(" (Kernel RBF)", " RBF")
        sub_full = summary_df[(summary_df["model_canonical"] == m_name) & (summary_df["feature_space"] == "Full_Raw_Scaled")].set_index("split_name").reindex(split_order)
        sub_pca = summary_df[(summary_df["model_canonical"] == m_name) & (summary_df["feature_space"] == "PCA_90pct")].set_index("split_name").reindex(split_order)
        ax11.plot(split_x, sub_full["val_f1"], color=col, marker=mk, linestyle="-", linewidth=2.3, markersize=6.5, label=f"{short_lbl} – Full 81D")
        ax11.plot(split_x, sub_pca["val_f1"], color=col, marker=mk, linestyle="--", linewidth=1.7, markersize=5.5, alpha=0.78, label=f"{short_lbl} – PCA 90%")

    ax11.set_xticks(split_x)
    ax11.set_xticklabels(split_labels, fontsize=9.5)
    ax11.set_ylim(0.58, 1.01)
    ax11.set_ylabel("Validation F1-score", fontsize=9.8)
    ax11.set_xlabel("Tỷ lệ chia phân tầng Train : Validation", fontsize=9.8)
    ax11.set_title("Độ ổn định hiệu năng qua 3 tỷ lệ chia (4:1, 7:3, 6:4 – Gốc vs. PCA 90%)", fontsize=11.3, fontweight="bold", pad=10)
    ax11.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=7.8, frameon=True, ncol=2)

    fig.suptitle(
        "Tổng Hợp Mục 2.4 – Đối Sánh Toàn Diện 04 Mô Hình Phân Loại Chủ Lực (Nhóm 1, 2, 3 – Gốc vs. Giảm Chiều)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)


def plot_all_classifiers_accuracy_latency_tradeoff(
    summary_df: pd.DataFrame,
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Vẽ biểu đồ đánh đổi Độ chính xác (F1/Recall) – Tốc độ suy luận & Đề xuất Kiến trúc Triển khai 2 Tầng."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.4), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Lấy trung bình qua 3 tỷ lệ chia để thời gian suy luận (µs/URL) và F1/Recall cực kỳ ổn định, không nhiễu đơn lẻ
    agg = (
        summary_df.groupby(["feature_space", "model_canonical"], as_index=False)
        .agg(
            val_f1=("val_f1", "mean"),
            val_recall=("val_recall", "mean"),
            val_fpr=("val_fpr", "mean"),
            val_roc_auc=("val_roc_auc", "mean"),
            infer_us_per_url=("infer_us_per_url", "mean"),
        )
    )
    # Lấy số liệu chuẩn split_4_1 cho nhãn chú thích nhất quán với bảng chính, dùng trung bình độ trễ 3 splits cho trục X ổn định
    df_4_1 = summary_df[summary_df["split_name"] == "split_4_1"][
        ["feature_space", "model_canonical", "val_f1", "val_recall", "val_fpr", "val_roc_auc"]
    ].merge(
        agg[["feature_space", "model_canonical", "infer_us_per_url"]],
        on=["feature_space", "model_canonical"],
        how="left",
    )

    # Panel trái: Pareto Trade-off (Latency log-scale vs. Validation F1) với 2 vùng triển khai rõ rệt
    ax0 = axes[0]

    # Tô nền 2 vùng kiến trúc triển khai
    ax0.axvspan(0.10, 2.2, ymin=0.45, ymax=0.98, color="#DCFCE7", alpha=0.55, zorder=0)
    ax0.axvspan(55.0, 250.0, ymin=0.66, ymax=0.98, color="#FEE2E2", alpha=0.55, zorder=0)
    ax0.text(
        0.115,
        1.024,
        "VÙNG TẦNG 1 – TRÌNH DUYỆT / EDGE (< 2 µs/URL)\nPhản hồi tức thời, lọc sớm bằng đặc trưng URL",
        fontsize=8.2,
        fontweight="bold",
        color="#166534",
        va="top",
        ha="left",
    )
    ax0.text(
        245.0,
        1.024,
        "VÙNG TẦNG 2 – TƯỜNG LỬA DOANH NGHIỆP\nKiểm tra sâu Full 81D / PCA 90% (F1 > 95.5%)",
        fontsize=8.2,
        fontweight="bold",
        color="#991B1B",
        va="top",
        ha="right",
    )

    model_colors = {
        "Gaussian Naïve Bayes": "#64748B",
        "Decision Tree (Pruned)": "#059669",
        "Logistic Regression (L2)": "#2563EB",
        "SVM (Kernel RBF)": "#DC2626",
    }
    space_markers = {
        "Full_Raw_Scaled": ("o", "Full 81D (URL+HTML+Ext)", 125),
        "PCA_90pct": ("D", "PCA 90% (52D)", 95),
        "URL_Only_Scaled": ("^", "URL-Only (55D – Phát hiện sớm)", 115),
    }

    # Vị trí offset thủ công tinh chỉnh cho từng điểm quan trọng để tuyệt đối không đè chữ
    label_offsets: dict[tuple[str, str], tuple[float, float, str]] = {
        ("Full_Raw_Scaled", "SVM (Kernel RBF)"): (-18, 6, "right"),
        ("PCA_90pct", "SVM (Kernel RBF)"): (-18, -22, "right"),
        ("URL_Only_Scaled", "SVM (Kernel RBF)"): (-12, -22, "right"),
        ("Full_Raw_Scaled", "Logistic Regression (L2)"): (12, 10, "left"),
        ("Full_Raw_Scaled", "Decision Tree (Pruned)"): (12, -16, "left"),
        ("URL_Only_Scaled", "Decision Tree (Pruned)"): (12, 4, "left"),
        ("URL_Only_Scaled", "Logistic Regression (L2)"): (12, -16, "left"),
        ("Full_Raw_Scaled", "Gaussian Naïve Bayes"): (10, 6, "left"),
        ("URL_Only_Scaled", "Gaussian Naïve Bayes"): (12, -6, "left"),
    }

    for sp_key, (mk, _, sz) in space_markers.items():
        sub = df_4_1[df_4_1["feature_space"] == sp_key]
        for _, r in sub.iterrows():
            m_name = r["model_canonical"]
            col = model_colors[m_name]
            x_lat = float(r["infer_us_per_url"])
            y_f1 = float(r["val_f1"])
            ax0.scatter(
                [x_lat],
                [y_f1],
                c=col,
                marker=mk,
                s=sz,
                edgecolors="#0F172A",
                linewidth=1.1,
                zorder=5,
            )
            key = (sp_key, m_name)
            if key in label_offsets:
                dx, dy, ha = label_offsets[key]
                short_m = (
                    m_name.replace("Gaussian Naïve Bayes", "GNB")
                    .replace("Decision Tree (Pruned)", "DT Pruned")
                    .replace("Logistic Regression (L2)", "LogReg L2")
                    .replace("SVM (Kernel RBF)", "SVM RBF")
                )
                sp_tag = {"Full_Raw_Scaled": "Full", "PCA_90pct": "PCA90", "URL_Only_Scaled": "URL"}[sp_key]
                ax0.annotate(
                    f"{short_m} [{sp_tag}]\nF1={y_f1:.3f} | {x_lat:.1f} µs",
                    xy=(x_lat, y_f1),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    fontsize=7.6,
                    fontweight="bold" if (m_name == "SVM (Kernel RBF)" and sp_key == "Full_Raw_Scaled") or sp_key == "URL_Only_Scaled" and m_name in ("Decision Tree (Pruned)", "Logistic Regression (L2)") else "normal",
                    color="#0F172A",
                    arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.75},
                )

    # Đường nối minh họa luồng leo thang Kiến trúc 2 Tầng: URL-Only (Trình duyệt) -> SVM RBF Full (Tường lửa)
    t1_pt = df_4_1[(df_4_1["feature_space"] == "URL_Only_Scaled") & (df_4_1["model_canonical"] == "Logistic Regression (L2)")].iloc[0]
    t2_pt = df_4_1[(df_4_1["feature_space"] == "Full_Raw_Scaled") & (df_4_1["model_canonical"] == "SVM (Kernel RBF)")].iloc[0]
    ax0.annotate(
        "",
        xy=(float(t2_pt["infer_us_per_url"]) * 0.85, float(t2_pt["val_f1"]) - 0.004),
        xytext=(float(t1_pt["infer_us_per_url"]) * 1.45, float(t1_pt["val_f1"]) + 0.008),
        arrowprops={"arrowstyle": "->,head_width=0.35,head_length=0.45", "color": "#7C3AED", "lw": 2.0, "ls": "--", "connectionstyle": "arc3,rad=-0.16"},
        zorder=4,
    )
    ax0.text(
        7.5,
        0.875,
        "Luồng leo thang 2 Tầng\n(Chuyển URL nghi ngờ\nlên Tường lửa SVM RBF)",
        fontsize=8.0,
        fontweight="bold",
        color="#5B21B6",
        ha="center",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F5F3FF", "edgecolor": "#7C3AED", "alpha": 0.94},
    )

    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markeredgecolor="#0F172A", markersize=8, label="Full 81D (Tường lửa)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#475569", markeredgecolor="#0F172A", markersize=7, label="PCA 90% (52D)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#475569", markeredgecolor="#0F172A", markersize=8, label="URL-Only 55D (Trình duyệt)"),
    ]
    ax0.legend(handles=legend_handles, loc="lower right", fontsize=8.1, frameon=True)
    ax0.set_xscale("log")
    ax0.set_xlim(0.10, 260.0)
    ax0.set_ylim(0.59, 1.036)
    ax0.set_xlabel("Thời gian suy luận trung bình (µs / URL – thang log, càng trái càng nhanh)", fontsize=9.8)
    ax0.set_ylabel("Validation F1-score (càng cao càng chính xác)", fontsize=9.8)
    ax0.set_title("Đường biên đánh đổi Độ chính xác (F1) vs. Tốc độ suy luận", fontsize=11.4, fontweight="bold", pad=10)

    # Panel phải: Đối chiếu Recall (Bắt Phishing), Specificity (1 − FPR) & Vai trò trong Kiến trúc 2 Tầng
    ax1 = axes[1]
    tier_candidates = [
        ("URL_Only_Scaled", "Logistic Regression (L2)", "Tầng 1: LogReg L2\n[URL-Only 55D]"),
        ("URL_Only_Scaled", "Decision Tree (Pruned)", "Tầng 1: DT Pruned\n[URL-Only 55D]"),
        ("Full_Raw_Scaled", "Logistic Regression (L2)", "Dự phòng: LogReg L2\n[Full 81D]"),
        ("PCA_90pct", "SVM (Kernel RBF)", "Tầng 2 gọn: SVM RBF\n[PCA 90% – 52D]"),
        ("Full_Raw_Scaled", "SVM (Kernel RBF)", "Tầng 2 chính: SVM RBF\n[Full 81D]"),
    ]
    rows_p = []
    for sp_k, m_k, lbl in tier_candidates:
        r = df_4_1[(df_4_1["feature_space"] == sp_k) & (df_4_1["model_canonical"] == m_k)].iloc[0]
        rows_p.append(
            {
                "label": lbl,
                "recall": float(r["val_recall"]) * 100.0,
                "spec": (1.0 - float(r["val_fpr"])) * 100.0,
                "f1": float(r["val_f1"]) * 100.0,
                "lat": float(r["infer_us_per_url"]),
            }
        )
    p_df = pd.DataFrame(rows_p)
    y_pos = np.arange(len(p_df))
    h = 0.25

    b_rec = ax1.barh(y_pos + h, p_df["recall"], height=h, color=COLOR_PHISHING, alpha=0.90, edgecolor="#1E293B", linewidth=0.5, label="Recall – Bắt trúng Phishing (%)")
    b_spc = ax1.barh(y_pos, p_df["spec"], height=h, color=COLOR_LEGITIMATE, alpha=0.88, edgecolor="#1E293B", linewidth=0.5, label="Specificity (1−FPR) – Tránh chặn nhầm (%)")
    b_f1 = ax1.barh(y_pos - h, p_df["f1"], height=h, color="#059669", alpha=0.88, edgecolor="#1E293B", linewidth=0.5, label="F1-score tổng hợp (%)")

    for i, r in p_df.iterrows():
        ax1.text(r["recall"] + 0.4, i + h, f"{r['recall']:.1f}%", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#991B1B")
        ax1.text(r["spec"] + 0.4, i, f"{r['spec']:.1f}%", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#1E3A8A")
        ax1.text(r["f1"] + 0.4, i - h, f"{r['f1']:.1f}%  ({r['lat']:.1f} µs)", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#065F46")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(p_df["label"], fontsize=8.8, fontweight="bold")
    ax1.set_xlim(75.0, 108.5)
    ax1.set_xlabel("Hiệu năng đánh giá trên tập Validation 4:1 (%)", fontsize=9.8)
    ax1.set_title("Chỉ số vận hành cho Kiến trúc Lai 2 Tầng (Trình duyệt + Tường lửa)", fontsize=11.3, fontweight="bold", pad=10)
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)

    fig.suptitle(
        "Tổng Hợp Mục 2.4 – Đánh Đổi Độ Chính Xác vs. Tốc Độ Suy Luận & Đề Xuất Kiến Trúc Triển Khai 2 Tầng",
        fontsize=13.3,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path, dpi=dpi)
