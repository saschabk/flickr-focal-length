"""The type teacher: a small classifier on frozen CLIP + DINOv2 features.

It averages the probabilities of two models trained on your hand labels: logistic
regression (straight-line boundaries) and an RBF support vector machine (curved ones).
Each feature block is scaled to unit length first, so no block dominates. Chosen by
cross-validation on the training labels (grouped by person) over a single standardised
logistic regression.
"""
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def unit_blocks(X: np.ndarray, block: int = 768) -> np.ndarray:
    """Scale each 768-number block (CLIP letterbox, CLIP center, DINOv2) to unit length."""
    out = X.astype(np.float32).copy()
    for k in range(0, X.shape[1], block):
        out[:, k:k + block] /= np.linalg.norm(out[:, k:k + block], axis=1, keepdims=True) + 1e-9
    return out


class Teacher:
    def __init__(self, c_lr: float = 0.6, c_svm: float = 1.0):
        self.c_lr, self.c_svm = c_lr, c_svm

    def fit(self, X, y):
        X = unit_blocks(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.lr = LogisticRegression(C=self.c_lr, max_iter=5000, class_weight="balanced").fit(X, y)
            self.svm = SVC(C=self.c_svm, class_weight="balanced", probability=True, random_state=0).fit(X, y)
        return self

    def predict_proba(self, X):
        X = unit_blocks(X)
        return (self.lr.predict_proba(X) + self.svm.predict_proba(X)) / 2

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
