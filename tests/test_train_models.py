import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.preprocessing import CATEGORICAL, DOMAINS, load_training, make_cv
from src.train_models import configurations


class TrainingTests(unittest.TestCase):
    def test_small_pipelines(self):
        X = pd.DataFrame({k: [DOMAINS[k][0]] * 40 for k in CATEGORICAL})
        X["SeniorCitizen"] = 0
        X["tenure"] = np.arange(40)
        X["MonthlyCharges"] = 40.
        X["TotalCharges"] = X.tenure * 40
        y = np.arange(40) % 2
        setups = list(configurations())
        self.assertEqual(len(setups), 11)
        for info, pipe in setups:
            with self.subTest(key=info["config"]):
                self.assertEqual(pipe[-1].random_state, 42)
                self.assertEqual(pipe[0][0].engineered, info["variant"] == "extra")
                fitted = clone(pipe).fit(X, y)
                self.assertEqual(fitted.predict_proba(X).shape, (40, 2))

    def test_shared_folds(self):
        X, y = load_training()
        self.assertFalse({"customerID", "Churn"} & set(X))
        for (a, b), (c, d) in zip(make_cv().split(X, y), make_cv().split(X, y)):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)
            self.assertFalse(set(a) & set(b))
