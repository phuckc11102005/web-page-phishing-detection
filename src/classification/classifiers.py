"""Module phân loại có giám sát (Mục 2.4a, 2.4b) – Phương án 3: 04 mô hình phủ đủ 3 nhóm."""

from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def get_classifier_catalog(random_seed: int = 42) -> dict[str, object]:
    """Danh mục 04 mô hình phân loại chủ lực đã chốt theo Phương án 3:
    - Nhóm 1: Gaussian Naïve Bayes (Sinh - Generative), Decision Tree (Phi tuyến, dễ giải thích & cắt tỉa)
    - Nhóm 2: Logistic Regression (Phân biệt Tuyến tính, hiệu chỉnh L2/L1, tốc độ cao cho trình duyệt)
    - Nhóm 3: SVM Kernel RBF (Phân biệt Phi tuyến lề cực đại, độ chính xác cao cho tường lửa)
    """
    return {
        "gaussian_nb": GaussianNB(var_smoothing=1e-8),
        "decision_tree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=5,
            ccp_alpha=0.001,
            random_state=random_seed,
        ),
        "logistic_regression": LogisticRegression(C=1.0, max_iter=1000, random_state=random_seed),
        "svm_rbf": SVC(kernel="rbf", C=1.0, gamma="scale", probability=False, random_state=random_seed),
    }
