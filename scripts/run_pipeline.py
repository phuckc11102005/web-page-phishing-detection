"""Điểm vào dòng lệnh (CLI) để chạy tái lập các giai đoạn thực nghiệm của dự án."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Đảm bảo import được package `src` khi gọi từ thư mục gốc repository
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.classification.classifiers import run_group1_classification_stage
from src.data.preprocess import run_preprocessing_stage
from src.features.dimensionality_reduction import run_dimred_stage

STAGES = ("all", "preprocess", "dimred", "cluster", "classify", "regress")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline thực nghiệm Nhận diện sớm Trang web Lừa đảo (Phishing Detection)"
    )
    parser.add_argument(
        "--stage",
        choices=STAGES,
        default="all",
        help="Giai đoạn thực nghiệm cần chạy (tương ứng Mục 2.1 -> 2.4c).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "experiment_config.yaml",
        help="Đường dẫn tệp cấu hình YAML.",
    )
    return parser.parse_args()


def _print_preprocess_summary(artifacts) -> None:
    ov = artifacts.overview
    qr = artifacts.quality_report
    cs = artifacts.cleaning_summary

    print("\n================ TÓM TẮT GIAI ĐOẠN 2.1 – TIỀN XỬ LÝ DỮ LIỆU ================")
    print(f"- Dữ liệu gốc      : {ov['n_rows_raw']:,} bản ghi x {ov['n_cols_raw']} cột")
    print(
        f"- 3 nhóm đặc trưng : URL={ov['group_counts_raw']['URL']}, "
        f"HTML={ov['group_counts_raw']['HTML']}, "
        f"External={ov['group_counts_raw']['External']} (Tổng={ov['n_features_raw']})"
    )
    print(
        f"- Kiểm tra lỗi     : NaN={qr['total_missing_cells']} | "
        f"Full-dup={qr['full_duplicates']} | URL-dup={qr['url_duplicates']} | "
        f"Feature-dup={qr['feature_duplicates']}"
    )
    print(
        f"- Cột hằng (var=0) : {len(cs['dropped_zero_variance_cols'])} cột đã loại -> "
        f"{cs['dropped_zero_variance_cols']}"
    )
    print(
        f"- Sau làm sạch     : {cs['n_rows_after']:,} bản ghi x {cs['n_features_after']} đặc trưng "
        f"(URL={cs['active_group_counts']['URL']}, HTML={cs['active_group_counts']['HTML']}, "
        f"External={cs['active_group_counts']['External']})"
    )
    print(
        f"- Nhãn sau mã hóa  : legitimate(0)={cs['class_counts_after']['legitimate']:,}, "
        f"phishing(1)={cs['class_counts_after']['phishing']:,}"
    )
    print("- Các phép chia phân tầng dùng chung (stratify=y, random_state=42):")
    for _, row in artifacts.splits_summary_df.iterrows():
        print(
            f"    + {row['split_name']} [{row['ratio_label']}]: "
            f"Train={row['n_train']:,} ({row['train_phishing_pct']:.2f}% phishing) | "
            f"Val={row['n_val']:,} ({row['val_phishing_pct']:.2f}% phishing)"
        )
    print("- Đã xuất bảng thống kê vào : outputs/tables/")
    print("- Đã xuất biểu đồ (300 dpi) : outputs/figures/")
    print("- Đã lưu dữ liệu sạch vào   : data/interim/dataset_cleaned.csv")
    print("===========================================================================\n")


def _print_dimred_summary(artifacts) -> None:
    print("\n============= TÓM TẮT GIAI ĐOẠN 2.2 – GIẢM CHIỀU & TRỰC QUAN HÓA =============")
    print(f"- Phép chia tham chiếu (Zero Leakage): {artifacts.split_name}")
    print(
        f"- Số chiều đầu vào: {artifacts.n_features_input} -> "
        f"1/3 chiều: {artifacts.k_one_third} | "
        f">=90% phương sai: {artifacts.k_90_variance} | "
        f">=95% phương sai: {artifacts.k_95_variance}"
    )
    print("- Các mốc phương sai giải thích PCA:")
    for _, row in artifacts.variance_milestones_df.iterrows():
        print(
            f"    + k={int(row['n_components']):2d} (giảm {row['dim_reduction_pct']:5.1f}%): "
            f"Tích lũy={row['cumulative_evr_pct']:6.2f}%  | {row['milestone_note']}"
        )
    print("- So sánh nhanh PCA vs. Factor Analysis (tại k=6 và k=1/3 chiều):")
    for _, row in artifacts.comparison_df.iterrows():
        evr_txt = f"{row['variance_explained_pct']:.2f}%" if row["variance_explained_pct"] == row["variance_explained_pct"] else "N/A"
        mse_txt = f"{row['val_recon_mse']:.4f}" if row["val_recon_mse"] == row["val_recon_mse"] else "N/A"
        print(
            f"    + {row['method']:17s} (k={int(row['n_components']):2d}): "
            f"Var={evr_txt:>6s} | ValMSE={mse_txt:>6s} | "
            f"Max|r|={row['max_abs_corr_status']:.3f} | "
            f"Sil2D={row['val_class_silhouette_2d']:.3f} | "
            f"Time={row['fit_time_sec']:.2f}s"
        )
    print("- Đã xuất bảng so sánh vào  : outputs/tables/table_2_2_*")
    print("- Đã xuất biểu đồ (300 dpi) : outputs/figures/fig_2_2_*")
    print("=============================================================================\n")


def _print_group1_classify_summary(artifacts) -> None:
    print("\n========= TÓM TẮT GIAI ĐOẠN 2.4 – PHÂN LOẠI NHÓM 1 (GNB & DECISION TREE) =========")
    print(f"- GaussianNB var_smoothing tối ưu (4:1): {artifacts.best_var_smoothing:.0e}")
    df_4_1 = artifacts.all_scenarios_df[artifacts.all_scenarios_df["split_name"] == "split_4_1"]
    print("- Kết quả trên kịch bản chuẩn 4:1 (80% - 20%):")
    for _, row in df_4_1.iterrows():
        print(
            f"    + [{row['feature_space']:18s}] {row['model']:31s} | "
            f"TrF1={row['train_f1']:.4f} | ValF1={row['val_f1']:.4f} | "
            f"Gap={row['overfit_gap_f1']:+.4f} | AUC={row['val_roc_auc']:.4f} | "
            f"FPR={row['val_fpr']:.3f} | {row['infer_us_per_url']:.1f} us/URL"
        )
    print("- Top 5 đặc trưng quan trọng nhất (Decision Tree Pruned):")
    for _, row in artifacts.feature_importance_df.head(5).iterrows():
        print(f"    + {row['feature']:25s} [{row['group']:8s}]: {row['importance_pct']:.2f}%")
    print("- Đã xuất bảng kết quả vào  : outputs/tables/table_2_4_group1_*")
    print("- Đã xuất biểu đồ (300 dpi) : outputs/figures/fig_2_4_group1_*")
    print("==================================================================================\n")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    raw_csv = REPO_ROOT / cfg["dataset"]["raw_path"]

    print(f"[INFO] Dự án: {cfg['project']['title']}")
    print(f"[INFO] Seed cố định: {cfg['project']['random_seed']} | Stage: {args.stage}")
    print(f"[INFO] Đường dẫn dữ liệu dự kiến: {raw_csv}")

    if not raw_csv.exists():
        print(
            "[WARN] Chưa tìm thấy tệp dữ liệu gốc tại data/raw/dataset_phishing.csv.\n"
            "       Hãy tải dữ liệu từ Kaggle và đặt vào data/raw/ trước khi chạy thực nghiệm."
        )
        return

    if args.stage in ("all", "preprocess"):
        print("[INFO] Đang chạy Giai đoạn 2.1: Tiền xử lý dữ liệu...")
        artifacts = run_preprocessing_stage(cfg, REPO_ROOT, save_outputs=True)
        _print_preprocess_summary(artifacts)

    if args.stage in ("all", "dimred"):
        print("[INFO] Đang chạy Giai đoạn 2.2: Giảm chiều & Trực quan hóa dữ liệu...")
        dim_artifacts = run_dimred_stage(cfg, REPO_ROOT, save_outputs=True)
        _print_dimred_summary(dim_artifacts)

    if args.stage in ("all", "classify"):
        print("[INFO] Đang chạy Giai đoạn 2.4 (Nhóm 1): Phân loại GaussianNB & Decision Tree...")
        cls_artifacts = run_group1_classification_stage(cfg, REPO_ROOT, save_outputs=True)
        _print_group1_classify_summary(cls_artifacts)

    if args.stage in ("cluster", "regress"):
        print(f"[INFO] Stage '{args.stage}' sẽ được triển khai ở các giai đoạn tiếp theo.")


if __name__ == "__main__":
    main()
