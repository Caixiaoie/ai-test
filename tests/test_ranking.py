import unittest
import numpy as np
from ml.factors import step
from ml.ranking import holdout, top
from ml.data import matrices
from ml.recommend import Hybrid


class Ranking(unittest.TestCase):
    def test_split(self):
        R, W = matrices()
        train, test = holdout(R)
        self.assertFalse((train*test).any())
        np.testing.assert_array_equal(train+test, R)
        self.assertEqual(int((train.sum(1)<3).sum()), 20)
        self.assertEqual(top([20, 1, 3], [1, 0, 0]), [2, 1])

    def test_laplacian(self):
        R = np.eye(2)
        W = np.array([[0., .7], [.7, 0.]])
        P, Q = np.array([[1.], [-1.]]), np.zeros((2, 1))
        loss, grad, _ = step(R, W, P, Q)
        self.assertLess(step(R, W, P-.01*grad, Q)[0], loss)
        diff = np.array([[1e-5], [0.]])
        numeric = (step(R, W, P+diff, Q)[0] - step(R, W, P-diff, Q)[0]) / 2e-5
        self.assertAlmostEqual(grad[0, 0], numeric)

    def test_batch(self):
        r, w = matrices()
        model = Hybrid(r, w)
        ids = [51, 292, 100]
        np.testing.assert_allclose(model.score(ids), np.vstack([model.score([i]) for i in ids]))
