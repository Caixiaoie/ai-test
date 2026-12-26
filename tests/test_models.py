import unittest
import numpy as np
from ml.logistic import objective
from ml.cluster import silhouette, kmeans
from ml.features import split, vocabulary
from ml.data import read


class Models(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(19)
        x, y = rng.random((4, 3)), np.eye(4)
        w, b = rng.random((3, 4)), rng.random(4)
        _, dw, db = objective(x, y, w, b, .1)
        for arr, grad in ((w, dw), (b, db)):
            for idx in np.ndindex(arr.shape):
                old = arr[idx]
                arr[idx] = old + 1e-6
                hi = objective(x, y, w, b, .1)[0]
                arr[idx] = old - 1e-6
                lo = objective(x, y, w, b, .1)[0]
                arr[idx] = old
                self.assertAlmostEqual(grad[idx], (hi-lo)/2e-6, places=6)

    def test_no_leak(self):
        parts = [set(x["text"] for x in s) for s in split(read("texts"))]
        self.assertEqual(len(set.union(*parts)), sum(map(len, parts)))
        self.assertIn("甲乙", vocabulary([{"text": "甲乙丙"}]))

    def test_cluster(self):
        x = np.array([[0.], [0.], [8.]])
        labels, history = kmeans(x, 2, 7)
        self.assertTrue(np.all(np.diff(history) <= 0))
        self.assertAlmostEqual(silhouette(abs(x-x.T), labels), 2/3)
