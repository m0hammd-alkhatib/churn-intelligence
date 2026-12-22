import unittest

import pandas as pd
from PIL import Image

from src import eda
from src.data_split import TEST


class EdaTests(unittest.TestCase):
    def test_denominators(self):
        rows = eda.summarize(pd.Series([1, 0, 0, 1]), pd.Series(list("aaab")))
        self.assertAlmostEqual(rows.rate_pct.iloc[0], 100 / 3)
        self.assertEqual(rows.share_of_churn_pct.iloc[0], 50)
        self.assertTrue(rows.small.all())

    def test_holdout_rejected(self):
        with self.assertRaises(ValueError):
            eda.load_verified(TEST, eda.TRAIN_HASH)

    def test_tables(self):
        data = eda.load_verified(eda.TRAIN, eda.TRAIN_HASH)
        results = eda.analyze(data)
        for name, frame in results.items():
            saved = pd.read_csv(eda.REPORTS / "tables" / f"{name}.csv")
            self.assertFalse(saved.isna().any().any())
            pd.testing.assert_frame_equal(frame.astype({"group": "str"}) if name == "segments"
                                          else frame, saved, check_dtype=False)
        segments = results["segments"]
        self.assertEqual(segments.feature.nunique(), 20)
        for _, rows in segments.groupby("feature"):
            self.assertEqual(rows.customers.sum(), len(data))
            self.assertEqual(rows.churned.sum(), data.Churn.sum())
            self.assertAlmostEqual(rows.share_of_churn_pct.sum(), 100)
            self.assertTrue(rows.rate_pct.between(0, 100).all())

    def test_exports(self):
        charts = list((eda.REPORTS / "figures").glob("*.png"))
        self.assertEqual(len(charts), 11)
        for path in charts:
            with Image.open(path) as image:
                self.assertEqual(image.format, "PNG")
                self.assertAlmostEqual(image.info["dpi"][0], 300, places=1)
                image.verify()
