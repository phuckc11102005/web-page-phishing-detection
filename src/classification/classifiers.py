"""Module phân loại có giám sát (Mục 2.4a, 2.4b): bao phủ cả 3 nhóm mô hình bắt buộc."""

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


def get_classifier_catalog(random_seed: int = 42) -> dict[str, object]:
    """Danh mục các mô hình phân loại đại diện cho 3 nhóm trong đề cương:
    - Nhóm 1: Naive Bayes (Sinh), K-NN, Decision Tree
    - Nhóm 2: Logistic Regression (Tuyến tính phân biệt), MLP (Phi tuyến phân biệt)
    - Nhóm 3: SVM (Linear & RBF Kernel)
    """
    return {
        # Nhóm 1
        "gaussian_nb": GaussianNB(var_smoothing=1e-8),
        "knn": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "decision_tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=random_seed),
        # Nhóm 2
        "logistic_regression": LogisticRegression(C=1.0, max_iter=1000, random_state=random_seed),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            alpha=1e-3,
            early_stopping=True,
            max_iter=300,
            random_state=random_seed,
        ),
        # Nhóm 3
        "svm_linear": SVC(kernel="linear", C=1.0, probability=False, random_state=random_seed),
        "svm_rbf": SVC(kernel="rbf", C=1.0, gamma="scale", probability=False, random_state=random_seed),
    }
