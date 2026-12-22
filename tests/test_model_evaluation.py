import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.model_evaluation import positive, scores, aggregate
from src.train_models import LOCAL, TABLES
from src.preprocessing import make_cv, load_training


class EvaluationTests(unittest.TestCase):
    def test_positive(self):
        model = Mock(classes_=[1, 0])
        model.predict_proba.return_value = np.array([[.8, .2]])
        self.assertEqual(positive(model, None)[0], .8)
        for p in [np.nan, np.inf, 1.1, -.1]:
            model.predict_proba.return_value = np.array([[p, 0]])
            with self.assertRaises(ValueError):
                positive(model, None)

    def test_metrics(self):
        y = [0, 1, 0, 1]
        self.assertTrue(all(v == 1 for v in scores(y, [0, .5, .1, .9]).values()))
        dummy = scores(y, [0] * 4)
        self.assertEqual(dummy["precision"], 0)
        self.assertEqual(dummy["f1"], 0)
        self.assertEqual(dummy["ap"], .5)

    def test_saved_predictions(self):
        X, y = load_training()
        expected = np.zeros(len(y))
        for fold, (_, valid) in enumerate(make_cv().split(X, y), 1):
            expected[valid] = fold
        data = pd.read_csv(LOCAL / "oof.csv")
        self.assertEqual(data.config.nunique(), 11)
        for _, g in data.groupby("config"):
            g = g.sort_values("train_row")
            np.testing.assert_array_equal(g.train_row, np.arange(len(y)))
            np.testing.assert_array_equal(g.actual, y)
            np.testing.assert_array_equal(g.fold, expected)
            np.testing.assert_array_equal(g.predicted, g.probability >= .5)
            self.assertTrue(g.probability.between(0, 1).all())

    def test_aggregation(self):
        folds = pd.read_csv(TABLES / "cv_fold_results.csv")
        self.assertEqual(len(folds), 55)
        for row in aggregate(folds).itertuples():
            ap = folds.loc[folds.config == row.config, "ap"]
            self.assertAlmostEqual(row.ap_mean, np.mean(ap))
            self.assertAlmostEqual(row.ap_std, np.std(ap, ddof=1))
