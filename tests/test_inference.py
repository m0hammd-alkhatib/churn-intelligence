import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.inference import Predictor, FINAL, FILES, ROOT, verify, positive
from src.preprocessing import load_training


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service=Predictor()
        cls.X=load_training()[0].iloc[[3,1,5]].copy()

    def test_single_batch(self):
        X=self.X
        before=X.copy()
        out=self.service.batch(X)
        self.assertEqual(out.index.tolist(),X.index.tolist())
        self.assertEqual(out.to_dict("records"),[self.service.single(r) for r in X.to_dict("records")])
        pd.testing.assert_frame_equal(out,Predictor().batch(X.iloc[:,::-1]))
        pd.testing.assert_frame_equal(X,before)

    def test_input(self):
        X=self.X
        for frame in [X.drop(columns="Contract"),X.assign(Churn=0),X.assign(customerID="ID"),
                      X.assign(Contract="Unknown"),X.assign(tenure=-1),X.assign(MonthlyCharges=np.nan),
                      X.assign(PhoneService="No",MultipleLines="Yes"),
                      X.assign(InternetService="No",TechSupport="Yes"),
                      X.assign(InternetService="DSL",OnlineSecurity="No internet service")]:
            with self.assertRaises(ValueError):
                self.service.batch(frame)

    def test_checksum(self):
        with TemporaryDirectory(dir=ROOT/"tests") as tmp:
            folder=Path(tmp)
            for name in (*FILES,"model_manifest.json"):
                (folder/name).write_bytes((FINAL/name).read_bytes())
            verify(folder)
            (folder/FILES[2]).write_text("{}")
            with self.assertRaises(ValueError):
                Predictor(folder)

    def test_class_order(self):
        mock=Mock(classes_=[1,0])
        mock.predict_proba.return_value=np.array([[.6,.4]])
        self.assertEqual(positive(mock,self.X)[0],.6)
        names=self.service.pipeline[0].get_feature_names_out()
        self.assertEqual(len(names),46)
        self.assertEqual(names.tolist(),json.loads((FINAL/FILES[1]).read_text())["transformed"])
