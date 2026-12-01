"""Module tiền xử lý dữ liệu (Mục 2.1): đọc dữ liệu, thống kê sơ bộ, làm sạch và chuẩn hóa."""

from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler


def load_raw_dataset(csv_path: Path) -> pd.DataFrame:
    """Đọc bộ dữ liệu gốc Web Page Phishing Detection từ data/raw/."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu tại {csv_path}. "
            "Vui lòng tải từ Kaggle theo hướng dẫn trong DATA_AND_EXPERIMENTS_GUIDE.txt."
        )
    return pd.read_csv(csv_path)


def build_scaler(scaler_name: str = "standard"):
    """Khởi tạo bộ chuẩn hóa thang đo (chỉ fit trên tập train để tránh rò rỉ dữ liệu)."""
    scalers = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
    }
    if scaler_name not in scalers:
        raise ValueError(f"Scaler không hợp lệ: {scaler_name}. Chọn trong {list(scalers)}")
    return scalers[scaler_name]()
