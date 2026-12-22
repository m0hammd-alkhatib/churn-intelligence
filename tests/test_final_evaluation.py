import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import final_evaluation as fe


class FinalEvaluationTests(unittest.TestCase):
    def test_bootstrap(self):
        y=np.tile([0,0,1,1],10)
        p=np.tile([.1,.4,.4,.9],10)
        m,ci=fe.summarize(y,p,.31,20)
        self.assertEqual(m.tp.tolist(),[10,20])
        self.assertEqual(m.fp.tolist(),[0,10])
        self.assertEqual(m.specificity.tolist(),[1,.5])
        pd.testing.assert_frame_equal(ci,fe.summarize(y,p,.31,20)[1])

    def test_immutability(self):
        self.assertEqual(fe.verify(),"4171d5f7b524aac7ad3bbec8f78c3254296501427e32873483e5367986535b82")
        with patch.object(fe,"load_verified") as loader:
            with self.assertRaises(FileExistsError):
                fe.main()
            loader.assert_not_called()
        self.assertEqual(fe.verify(),fe.Predictor().freeze)

    def test_split(self):
        from src.preprocessing import load_training
        train=load_training()[0]
        if os.getenv("TRAINING_ONLY_TESTS", "1") == "1":
            counts = pd.read_csv(fe.ROOT/"reports/tables/final_confusion_matrices.csv")
            self.assertEqual(len(train),5634)
            self.assertTrue(counts[["tn","fp","fn","tp"]].sum(axis=1).eq(1409).all())
            self.assertTrue(counts[["tp","fn"]].sum(axis=1).eq(374).all())
            return
        predictions=pd.read_csv(fe.FINAL/"holdout_predictions.csv")
        from src.data_split import TRAIN
        self.assertEqual(len(train),5634)
        self.assertEqual(predictions.customerID.nunique(),1409)
        self.assertTrue(set(pd.read_csv(TRAIN).customerID).isdisjoint(predictions.customerID))
