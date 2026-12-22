import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import model_optimization as opt
from src.preprocessing import CATEGORICAL, DOMAINS


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.y = pd.Series([0,0,0,1]*20)
        self.X = pd.DataFrame({c:[DOMAINS[c][0]]*80 for c in CATEGORICAL})
        self.X["SeniorCitizen"] = 0
        self.X["tenure"] = np.arange(80)
        self.X["MonthlyCharges"] = 20.
        self.X["TotalCharges"] = self.X.tenure * 20

    def test_weighting(self):
        for name in opt.MODELS:
            model, opts = opt.estimator(name,opt.space(name)[0],True,self.y)
            if name.startswith("XGB"):
                self.assertEqual(model.scale_pos_weight,3)
            elif name.startswith("Gradient"):
                self.assertAlmostEqual(opts["sample_weight"][3]/opts["sample_weight"][0],3)
            else:
                self.assertEqual(model.class_weight,"balanced")

    def test_spaces(self):
        with threadpool_limits(1):
            for name in opt.MODELS:
                for params in opt.space(name):
                    estimator, kw = opt.estimator(name, params, False, self.y)
                    estimator.fit(self.X[["tenure"]],self.y,**kw)

    def test_nested(self):
        for a,b in opt.make_cv().split(self.X,self.y):
            for (t,v),(t2,v2) in zip(opt.inner_splits(self.y.iloc[a]),opt.inner_splits(self.y.iloc[a])):
                self.assertFalse(set(a[t]) & (set(a[v]) | set(b)))
                self.assertFalse(set(a[v]) & set(b))
                np.testing.assert_array_equal(t,t2)
                np.testing.assert_array_equal(v,v2)

    def test_fit_isolation(self):
        prep = opt.make_preprocessor()
        with patch.object(opt,"make_preprocessor",return_value=prep):
            opt.fit_partition("Logistic-base",opt.space("Logistic-base")[0],False,
                              self.X.iloc[:60],self.y.iloc[:60],self.X.iloc[60:])
        self.assertEqual(prep[-1].named_transformers_["num"].mean_[0],29.5)

    def test_training_only(self):
        from src.data_split import TRAIN
        from src.preprocessing import TRAIN_HASH
        with patch("src.preprocessing.load_verified",return_value=self.X.assign(
                customerID=self.X.index,Churn=self.y)) as read:
            opt.load_training()
            read.assert_called_once_with(TRAIN,TRAIN_HASH)
