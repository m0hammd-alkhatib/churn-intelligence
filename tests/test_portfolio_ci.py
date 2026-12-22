"""Source-only portfolio checks using the demo requirements and standard library."""

import http.client
import io
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def check_health():
    deadline = monotonic() + 45
    while monotonic() < deadline:
        connection = http.client.HTTPConnection("127.0.0.1", 8501, timeout=2)
        try:
            connection.request("GET", "/_stcore/health")
            response = connection.getresponse()
            if response.status == 200 and response.read() == b"ok":
                print("Streamlit health check passed")
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        sleep(0.5)
    raise SystemExit("Streamlit health check timed out")


class PortfolioChecks(unittest.TestCase):
    def test_source_checkout(self):
        for name in ("data", "models", ".runtime-private", "reports/tables", "reports/figures"):
            self.assertFalse((ROOT / name).exists(), name)

    def test_synthetic_generation(self):
        from dashboard.demo import scenarios

        customers = scenarios()
        pd.testing.assert_frame_equal(customers, scenarios())
        self.assertEqual(customers.shape, (1080, 20))
        self.assertNotIn("customerID", customers)
        self.assertEqual(set(customers["Churn"]), {0, 1})
        self.assertTrue(customers.notna().all().all())
        self.assertTrue(customers.groupby(["Contract", "InternetService"]).size().eq(120).all())

    def test_safe_mode_and_restricted_paths(self):
        # A fresh interpreter avoids imports from the authorized test suite.
        script = """
import sys
from streamlit.testing.v1 import AppTest

for mode in (None, "bad-value"):
    import os
    if mode is None:
        os.environ.pop("CHURN_APP_MODE", None)
    else:
        os.environ["CHURN_APP_MODE"] = mode
    app = AppTest.from_file("app.py", default_timeout=45)
    app.query_params["mode"] = "local"
    app.run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "1,080"
    assert len(app.session_state.pages) == 7

assert not {"src.inference", "dashboard.services", "dashboard.data_access"} & set(sys.modules)
"""
        subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, check=True, timeout=100)

    def test_public_destinations(self):
        names = ("analytics", "single_prediction", "batch_prediction",
                 "model_performance", "explainable_ai", "model_information")
        for name in names:
            with self.subTest(page=name):
                app = AppTest.from_string(
                    f"from dashboard.demo import render; render({name!r}, 'Preview')",
                    default_timeout=45,
                ).run()
                self.assertFalse(app.exception or app.error)
                self.assertFalse(app.get("file_uploader"))
                if name not in ("analytics",):
                    self.assertFalse(app.metric)
                if name.endswith("_prediction"):
                    self.assertIn("Live inference is unavailable", app.info[0].value)

    def test_guarded_exports(self):
        from dashboard import demo

        with patch.object(demo, "download") as download:
            page = AppTest.from_string(
                "from dashboard.demo import analytics; analytics(True)", default_timeout=45
            ).run()
            self.assertFalse(page.exception)
            frame = pd.read_csv(io.BytesIO(download.call_args.args[1]))
            self.assertEqual(frame["customers"].tolist(), [360, 360, 360])
            self.assertNotIn("customerID", frame)
            download.reset_mock()
            with patch.object(demo, "scenarios", return_value=demo.scenarios().head(10)):
                page.run()
                self.assertFalse(page.exception)
                self.assertFalse(page.metric)
                download.assert_not_called()


if __name__ == "__main__":
    if sys.argv[1:] == ["--health"]:
        check_health()
    else:
        unittest.main()
