import numpy as np
from ml.data import LABELS


def measure(actual, predicted):
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    denominators = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = 2 * matrix.diagonal() / np.maximum(denominators, 1)
    return dict(accuracy=round(float(np.trace(matrix) / len(actual)), 6),
                macro_f1=round(float(f1.mean()), 6), confusion=matrix.tolist())
