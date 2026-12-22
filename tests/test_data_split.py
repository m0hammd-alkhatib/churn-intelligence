import os
import unittest
from hashlib import sha256

import pandas as pd

from src import data_split as ds
from src.data_cleaning import SOURCE, SOURCE_HASH


class SplitTests(unittest.TestCase):
    def test_sources(self):
        for path, digest in [(SOURCE, SOURCE_HASH), (ds.OUTPUT, ds.CLEAN_HASH)]:
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), digest)

    def test_split(self):
        if os.getenv("TRAINING_ONLY_TESTS", "1") == "1":
            data = ds.load_verified(ds.TRAIN, "97c9849245172a9f734e98a1067ca12d9b3c65aade71864129d3342dbf94815d")
            train, valid = ds.split(data)
            self.assertTrue(set(train.customerID).isdisjoint(valid.customerID))
            for part, again in zip((train, valid), ds.split(data)):
                pd.testing.assert_frame_equal(part, again)
                self.assertLess(abs(part.Churn.mean() - data.Churn.mean()), .001)
            return
        data = ds.load_verified(ds.OUTPUT, ds.CLEAN_HASH)
        self.assertEqual(str(data.SeniorCitizen.dtype), "category")
        train, test = ds.split(data)
        self.assertEqual((len(train), len(test)), (5634, 1409))
        self.assertTrue(set(train.customerID).isdisjoint(test.customerID))
        for part, again, path in zip((train, test), ds.split(data), (ds.TRAIN, ds.TEST)):
            pd.testing.assert_frame_equal(part, again)
            self.assertLess(abs(part.Churn.mean() - data.Churn.mean()), .001)
            saved = pd.read_csv(path)
            saved["SeniorCitizen"] = saved.SeniorCitizen.astype("category")
            pd.testing.assert_frame_equal(part.reset_index(drop=True), saved)
