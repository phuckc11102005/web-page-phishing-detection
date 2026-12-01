"""Module trực quan hóa dữ liệu & kết quả thực nghiệm (xuất hình chuẩn dpi=300 cho báo cáo)."""

from pathlib import Path
import matplotlib.pyplot as plt

DEFAULT_DPI = 300


def save_figure(fig: plt.Figure, out_path: Path, dpi: int = DEFAULT_DPI) -> None:
    """Lưu hình ảnh chất lượng cao vào outputs/figures/."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
