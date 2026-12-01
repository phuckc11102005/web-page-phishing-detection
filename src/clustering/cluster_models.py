"""Module phân cụm không giám sát (Mục 2.3): K-Means, GMM (EM), DBSCAN."""

from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture


def build_clustering_model(method: str, n_clusters: int = 2, random_seed: int = 42, **kwargs):
    """Khởi tạo thuật toán phân cụm sau khi đã loại bỏ nhãn đầu ra `status`."""
    method = method.lower()
    if method == "kmeans":
        return KMeans(n_clusters=n_clusters, random_state=random_seed, n_init=10, **kwargs)
    if method == "gmm":
        return GaussianMixture(n_components=n_clusters, random_state=random_seed, **kwargs)
    if method == "dbscan":
        return DBSCAN(**kwargs)
    raise ValueError(f"Thuật toán phân cụm không hợp lệ: {method}")
