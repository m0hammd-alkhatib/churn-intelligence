"""Unit and snapshot tests for the Telco cleaning pipeline."""

import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src import data_cleaning as dc


class CleaningTests(unittest.TestCase):
    def setUp(self):
        from dashboard.services import example
        rows = [dict(example(i == 1), customerID=f"synthetic-{i}", Churn=target)
                for i, target in enumerate(["No", "No", "Yes"])]
        rows[0].update(PhoneService="No", MultipleLines="No phone service", MonthlyCharges=29.85, TotalCharges=29.85, tenure=1)
        self.raw = pd.DataFrame(rows).astype(str)

    def test_valid_copy(self):
        self.raw.loc[0, "Partner"] = " Yes "
        self.raw.loc[1, "OnlineBackup"] = "No internet service"
        original = self.raw.copy()
        clean = dc.clean_data(self.raw)
        pd.testing.assert_frame_equal(original, self.raw)
        self.assertEqual(clean.Partner.iloc[0], "Yes")
        self.assertEqual(clean.MultipleLines.iloc[0], "No phone service")
        self.assertEqual(clean.OnlineBackup.iloc[1], "No internet service")
        self.assertEqual(clean.Churn.tolist(), [0, 0, 1])
        self.assertEqual(str(clean.SeniorCitizen.dtype), "category")
        self.assertEqual(clean.TotalCharges.iloc[0], 29.85)

    def test_zero_tenure(self):
        self.raw["TotalCharges"] = ["  ", "", None]
        self.raw["tenure"] = "0"
        self.assertTrue(dc.clean_data(self.raw).TotalCharges.eq(0).all())

    def invalid(self, field, value):
        self.raw.loc[0, field] = value
        with self.assertRaisesRegex(ValueError, field):
            dc.clean_data(self.raw)

    def test_positive_tenure_missing_total(self):
        self.invalid("TotalCharges", "  ")

    def test_invalid_numbers(self):
        for field, value in [("tenure", "1.5"), ("tenure", "-1"),
                             ("MonthlyCharges", "inf"), ("MonthlyCharges", ""),
                             ("TotalCharges", "-2"), ("TotalCharges", "oops")]:
            with self.subTest(field=field, value=value):
                self.setUp()
                self.invalid(field, value)

    def test_invalid_zero_tenure_total(self):
        self.raw.loc[0, "tenure"] = "0"
        self.invalid("TotalCharges", "NA")

    def test_repeated_id(self):
        self.invalid("customerID", self.raw.customerID.iloc[1])

    def test_duplicate_record(self):
        self.raw.loc[0] = self.raw.loc[1]
        with self.assertRaisesRegex(ValueError, "duplicate record"):
            dc.clean_data(self.raw)

    def test_invalid_target(self):
        self.invalid("Churn", "Maybe")

    def test_invalid_category(self):
        self.invalid("SeniorCitizen", "2")

    def test_empty_category(self):
        self.invalid("Contract", "  ")

    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, "MonthlyCharges"):
            dc.clean_data(self.raw.drop(columns="MonthlyCharges"))

    def test_snapshot_integrity_and_reproducibility(self):
        original = dc.SOURCE.read_bytes()
        self.assertEqual(sha256(original).hexdigest(), dc.SOURCE_HASH)
        with TemporaryDirectory(dir=dc.ROOT / "tests") as folder:
            output = Path(folder) / "clean.csv"
            report = Path(folder) / "report.md"
            with patch.object(dc, "OUTPUT", output), patch.object(dc, "REPORT", report):
                dc.main()
                first = output.read_bytes(), report.read_bytes()
                dc.main()
                self.assertEqual(first, (output.read_bytes(), report.read_bytes()))
            raw = pd.read_csv(dc.SOURCE)
            saved = pd.read_csv(output)
            self.assertEqual(saved.shape, (7043, 21))
            pd.testing.assert_series_equal(saved.customerID, raw.customerID)
            self.assertTrue(saved.customerID.is_unique)
            self.assertFalse(saved.isna().any().any())
            self.assertEqual(saved.Churn.value_counts().to_dict(), {0: 5174, 1: 1869})
            blank = raw.TotalCharges.str.strip().eq("")
            self.assertEqual(blank.sum(), 11)
            self.assertTrue(raw.tenure[blank].eq(0).all())
            self.assertTrue(saved.TotalCharges[blank].eq(0).all())
            pd.testing.assert_series_equal(saved.TotalCharges[~blank],
                                           raw.TotalCharges[~blank].astype(float))
        self.assertEqual(dc.SOURCE.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
