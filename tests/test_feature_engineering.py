import unittest

import pandas as pd
from sklearn.base import clone

from src.feature_engineering import CustomerFeatures, EXTRA, YES_SERVICES
from src.preprocessing import load_training


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.X = load_training()[0].iloc[:3].copy()

    def test_candidates(self):
        X = self.X
        for service in YES_SERVICES:
            X[service] = ["Yes", "No", "No internet service"]
        X["MultipleLines"] = ["Yes", "No phone service", "No"]
        X["PhoneService"] = ["Yes", "No", "Yes"]
        X["InternetService"] = ["Fiber optic", "DSL", "No"]
        X["tenure"] = [6, 7, 0]
        X["Contract"] = ["Month-to-month", "One year", "Two year"]
        X["PaymentMethod"] = ["Credit card (automatic)", "Bank transfer (automatic)", "Mailed check"]
        before = X.copy()
        out = clone(CustomerFeatures(True)).fit_transform(X)
        self.assertEqual(out[list(EXTRA)].values.tolist(),
                         [[9, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 1], [1, 1, 0, 0, 0, 0]])
        pd.testing.assert_frame_equal(X, before)

    def test_schema(self):
        X = self.X
        for invalid in [X.drop(columns="gender"), X.assign(Churn=1), X.assign(customerID="id"),
                        X.assign(tenure=1.2), X.assign(SeniorCitizen=2), X.assign(Contract=1),
                        X.assign(TotalCharges=float("inf")), X.assign(MonthlyCharges=None),
                        X.assign(tenure="2"), pd.concat([X, X[["tenure"]]], axis=1)]:
            with self.assertRaises(ValueError):
                CustomerFeatures().fit(invalid)
