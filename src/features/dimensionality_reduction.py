"""Module giảm chiều dữ liệu (Mục 2.2 & Mục 2.4c): PCA, TruncatedSVD, FactorAnalysis, t-SNE."""

import math
from sklearn.decomposition import PCA, TruncatedSVD, FactorAnalysis
from sklearn.manifold import TSNE


def compute_one_third_dim(n_features: int) -> int:
    """Tính số chiều xấp xỉ 1/3 số chiều ban đầu theo yêu cầu Mục 2.4(c)."""
    return max(1, round(n_features / 3))


def build_reducer(method: str, n_components: int | float, random_seed: int = 42):
    """Khởi tạo mô hình giảm chiều dữ liệu."""
    method = method.lower()
    if method == "pca":
        return PCA(n_components=n_components, random_state=random_seed)
    if method == "truncated_svd":
        return TruncatedSVD(n_components=int(n_components), random_state=random_seed)
    if method == "factor_analysis":
        return FactorAnalysis(n_components=int(n_components), random_state=random_seed)
    if method == "tsne":
        return TSNE(n_components=2, random_state=random_seed, init="pca")
    raise ValueError(f"Phương pháp giảm chiều chưa hỗ trợ: {method}")
