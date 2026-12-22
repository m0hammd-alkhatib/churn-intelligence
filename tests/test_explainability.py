"""Frozen SHAP checks, restricted to training examples."""
import json
import unittest

import numpy as np
from scipy.special import expit

from src.explainability import ChurnExplainer, FREEZE, TOL
from src.explainability_analysis import examples
from src.inference import verify
from src.preprocessing import load_training, TRAIN_HASH
from src.data_split import TRAIN
from src.inference import digest


class ExplanationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = ChurnExplainer()
        cls.X = load_training()[0].sample(32, random_state=42)
        cls.v, cls.g, cls.s, cls.errors, cls.z = cls.service.explain(cls.X)

    def test_frozen(self):
        self.assertEqual(verify(),FREEZE)
        self.assertEqual(digest(TRAIN),TRAIN_HASH)
        self.assertEqual(self.service.service.threshold,.31)

    def test_mapping(self):
        self.assertEqual(self.v.shape,(32,46))
        self.assertEqual(self.g.shape,(32,19))
        self.assertEqual(list(self.v),list(self.service.prep.get_feature_names_out()))
        self.assertTrue(np.isfinite(self.v.values).all())
        for name in self.g:
            cols=[k for k in self.v if k=="num__"+name or k.startswith("cat__"+name+"_")]
            self.assertTrue(cols)
            np.testing.assert_allclose(self.v[cols].sum(axis=1),self.g[name])

    def test_additive(self):
        margin=self.s.expected+self.v.sum(axis=1)
        np.testing.assert_allclose(self.s.margin,margin,atol=TOL,rtol=0)
        np.testing.assert_allclose(expit(margin),self.s.probability,atol=TOL,rtol=0)
        np.testing.assert_allclose(self.g.sum(axis=1), self.v.sum(axis=1),atol=TOL)

    def test_local(self):
        record=self.X.iloc[0].to_dict()
        out=self.service.single(record)
        json.dumps(out,allow_nan=False)
        for key,value in self.service.service.single(record).items():
            self.assertEqual(out[key],value)
        for key,sign in [("increasing",1),("decreasing",-1)]:
            values=[sign*r["contribution"] for r in out[key]]
            self.assertTrue(values and min(values)>0)
            self.assertEqual(values,sorted(values,reverse=True))

    def test_invalid(self):
        for record in [{},dict(self.X.iloc[0],Contract="Unknown"),
                       dict(self.X.iloc[0],PhoneService="No",MultipleLines="Yes")]:
            with self.assertRaises(ValueError):
                self.service.single(record)

    def test_examples(self):
        p=self.s.probability
        self.assertEqual(examples(self.X,p),examples(self.X,p))
        self.assertAlmostEqual(abs(p[examples(self.X,p)["near"]]-.31),abs(p-.31).min())
