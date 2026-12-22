"""Portable edition checks and authorized local regressions."""
import builtins
import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard import demo, services
from src.inference import validate

ROOT = Path(__file__).resolve().parents[1]


def application():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)


class DemoChecks(unittest.TestCase):
    def test_scenarios(self):
        frame = demo.scenarios()
        pd.testing.assert_frame_equal(frame, demo.scenarios())
        self.assertEqual(len(frame), 1080)
        self.assertEqual(set(frame.Churn), {0, 1})
        validate(frame.drop(columns="Churn"))

    def test_suppression(self):
        frame = demo.scenarios()
        self.assertTrue(demo.summary(frame.iloc[:361], "Contract").empty)
        self.assertTrue(demo.summary(frame.iloc[:19], "Contract").empty)
        rows = demo.summary(frame, "Contract")
        self.assertEqual(list(rows.customers), [360]*3)
        self.assertEqual(set(rows), {"segment", "rate", "customers", "retained", "churned"})

    def test_server_only_mode(self):
        for mode in (None, "LOCAL", "invalid", "demo"):
            with patch.dict(os.environ, CHURN_APP_MODE=mode or ""):
                if mode is None:
                    del os.environ["CHURN_APP_MODE"]
                app = application()
                app.query_params["mode"] = "local"
                app.run()
                self.assertFalse(app.error or app.exception)
                self.assertEqual(app.metric[0].value, "1,080")

    def test_no_private_reads(self):
        attempts = []
        def guard(original):
            def checked(file, *args, **kwargs):
                if isinstance(file, (str, os.PathLike)):
                    path = Path(file).absolute()
                    if path.is_relative_to(ROOT) and path.relative_to(ROOT).parts[:1] in [
                        ("data",), ("models",), ("reports",), (".runtime-private",)
                    ]:
                        attempts.append(path.name)
                        raise PermissionError
                return original(file, *args, **kwargs)
            return checked

        with patch.dict(os.environ, CHURN_APP_MODE="demo"), \
                patch.object(builtins, "open", guard(builtins.open)), \
                patch.object(io, "open", guard(io.open)), \
                patch.object(services, "engine") as engine:
            app = application().run()
            self.assertFalse(app.error or app.exception)
            for key, page in app.session_state.pages.items():
                self.assertTrue(callable(page._page))
                with patch.object(demo.st, "file_uploader") as upload:
                    # Render the callable in a separate Streamlit context.
                    screen = AppTest.from_string(
                        f"from dashboard.demo import render; render('{key}', 'Preview')",
                        default_timeout=60).run() if key != "overview" else app
                    self.assertFalse(screen.exception or screen.error)
                    upload.assert_not_called()
                    if key in ("single_prediction", "batch_prediction"):
                        self.assertIn("unavailable", screen.info[0].value)
                        self.assertFalse(screen.metric)
            engine.assert_not_called()
            self.assertEqual(attempts, [])

    def test_filters_and_reset(self):
        source = "from dashboard.demo import analytics; analytics(True)"
        a, b = [AppTest.from_string(source, default_timeout=60).run() for _ in range(2)]
        a.selectbox[0].select("One year").run()
        self.assertEqual(a.metric[0].value, "360")
        self.assertEqual(b.run().metric[0].value, "1,080")
        a.button[0].click().run()
        self.assertEqual(a.metric[0].value, "1,080")

    def test_missing_local_artifact(self):
        with patch.dict(os.environ, CHURN_APP_MODE="local"), \
                patch("dashboard.data_access.read", side_effect=FileNotFoundError("private-token")):
            app = application().run()
            self.assertIn("Required artifact unavailable", app.error[0].value)
            self.assertNotIn("private-token", app.error[0].value)



    def test_export_boundary(self):
        source = "from dashboard.demo import analytics; analytics(True)"
        with patch.object(demo, "download") as save:
            page = AppTest.from_string(source, default_timeout=60).run()
            self.assertFalse(page.exception)
            frame = pd.read_csv(io.BytesIO(save.call_args.args[1]))
            self.assertEqual(frame.customers.tolist(), [360] * 3)
            self.assertEqual(set(frame), {"segment", "customers", "retained", "churned", "rate"})
            save.reset_mock()
            with patch.object(demo, "scenarios", return_value=demo.scenarios().head(10)):
                page.run()
                self.assertTrue(page.info)
                self.assertFalse(page.metric or page.exception)
                save.assert_not_called()
