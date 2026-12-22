import unittest
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src import data_cleaning as dc, data_split as ds
from src import preprocessing as p


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = p.load_training()

    def test_groups(self):
        self.assertEqual(p.NUMERIC, ("tenure", "MonthlyCharges", "TotalCharges"))
        self.assertEqual(set(p.CATEGORICAL), set(dc.DOMAINS) - {"Churn"})
        self.assertEqual(set(self.X), set(p.FEATURES))
        self.assertFalse({"Churn", "customerID"} & set(self.X))
        self.assertEqual(str(self.X.SeniorCitizen.dtype), "category")
        pd.testing.assert_series_equal(self.y, pd.read_csv(ds.TRAIN).Churn)
        self.assertEqual(len(p.feature_dictionary()), 25)

    def test_factories(self):
        X = self.X.iloc[:100].copy()
        original = X.copy()
        for engineered in (False, True):
            for family in ("linear", "tree"):
                pipe = clone(p.make_preprocessor(family, engineered))
                self.assertIsInstance(pipe, Pipeline)
                values = pipe.fit_transform(X)
                self.assertEqual(values.shape, (100, 52 if engineered else 46))
                self.assertTrue(np.isfinite(values).all())
                np.testing.assert_allclose(values[:1], pipe.transform(X.iloc[:1, ::-1]))
                names = pipe.get_feature_names_out()
                other = clone(pipe).fit(X.iloc[:1])
                np.testing.assert_array_equal(names, other.get_feature_names_out())
                if family == "linear":
                    np.testing.assert_allclose(values[:, :3].mean(axis=0), 0, atol=1e-12)
                else:
                    np.testing.assert_allclose(values[:, :3], X[list(p.NUMERIC)])
        pd.testing.assert_frame_equal(original, X)

    def test_unknown(self):
        pipe = p.make_preprocessor().fit(self.X.iloc[:20])
        row = self.X.iloc[:1].assign(Contract="Flexible")
        mask = [name.startswith("cat__Contract_") for name in pipe.get_feature_names_out()]
        self.assertEqual(sum(mask), 3)
        self.assertEqual(pipe.transform(row)[:, mask].sum(), 0)

    def test_cv(self):
        seen = []
        for (fit, valid), (a, b) in zip(*(p.make_cv().split(self.X, self.y) for _ in range(2))):
            np.testing.assert_array_equal(fit, a)
            np.testing.assert_array_equal(valid, b)
            self.assertFalse(set(fit) & set(valid))
            self.assertEqual(self.y.iloc[valid].sum(), 299)
            seen.extend(valid)
        self.assertEqual(sorted(seen), list(range(len(self.X))))

    def test_files(self):
        hashes = {dc.SOURCE: dc.SOURCE_HASH, dc.OUTPUT: ds.CLEAN_HASH, ds.TRAIN: p.TRAIN_HASH,
                  ds.TEST: "bb965b65a41686f52ba452ea5c69f5073457c161ae47e8d2099f1d0b88b744d1"}
        for path, expected in hashes.items():
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), expected)
