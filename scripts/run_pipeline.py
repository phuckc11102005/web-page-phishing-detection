"""Điểm vào dòng lệnh (CLI) để chạy tái lập các giai đoạn thực nghiệm của dự án."""

import argparse
import sys
from pathlib import Path

# Đảm bảo import được package `src` khi gọi từ thư mục gốc repository
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config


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

    print("[INFO] Đã sẵn sàng dữ liệu để triển khai chi tiết các bước thực nghiệm.")


if __name__ == "__main__":
    main()
