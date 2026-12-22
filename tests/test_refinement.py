import io
import unittest
import pandas as pd
from streamlit.testing.v1 import AppTest
from dashboard import services
from dashboard.data_access import ROOT, table, read, REPORT
from dashboard.charts import segments


def open_page(name):
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120).run()
    return app.switch_page(f"dashboard/views/{name}.py").run()


class RefinementTests(unittest.TestCase):
    def test_profile_changes(self):
        app=open_page("single_prediction")
        app.button[1].click().run()
        self.assertEqual(app.number_input[0].value,56)
        app.button[-1].click().run()
        self.assertTrue(app.metric)
        for field in ["PhoneService","InternetService"]:
            app.selectbox(key="profile_"+field).select("No").run()
        self.assertFalse(app.metric)
        for field in ["MultipleLines","OnlineSecurity","OnlineBackup","DeviceProtection",
                      "TechSupport","StreamingTV","StreamingMovies"]:
            widget=app.selectbox(key="profile_"+field)
            self.assertTrue(widget.disabled)
            self.assertIn(widget.value,["No phone service","No internet service"])
        app.selectbox(key="profile_InternetService").select("DSL").run()
        self.assertFalse(app.selectbox(key="profile_TechSupport").disabled)
        app.button[2].click().run()
        self.assertEqual(app.number_input[0].value,3)
        self.assertFalse(app.exception or app.error)

    def test_empty_and_aggregate(self):
        app=open_page("analytics")
        self.assertEqual(app.dataframe[0].value.Customers.sum(),5634)
        self.assertEqual(len(app.get("download_button")),1)
        app.multiselect[1].set_value(["Fiber optic"])
        app.number_input(key="filter_min_MonthlyCharges").set_value(19.)
        app.number_input(key="filter_max_MonthlyCharges").set_value(20.).run()
        self.assertTrue(app.info)
        self.assertFalse(app.metric)
        data=pd.DataFrame({"Contract":["a","a","b"],"Churn":[0,1,0]})
        summary=pd.read_csv(io.StringIO(segments(data,"Contract").to_csv(index=False)))
        self.assertEqual(summary.retained.sum(),2)

    def test_review(self):
        x,_=services.parse(services.template())
        result=services.predict_batch(x,pd.Series(["=1","ABC"]))
        view=services.review_rows(result.iloc[::-1],"All")
        self.assertTrue(view.probability.is_monotonic_decreasing)
        self.assertEqual(services.review_rows(result,"Not flagged","abc").Row.tolist(),[2])
        flagged=services.review_rows(result,"Flagged")
        for rows in [result,flagged]:
            saved=pd.read_csv(io.BytesIO(services.export(rows)),converters={"probability":float})
            self.assertEqual(saved.Row.tolist(),rows.Row.tolist())
            self.assertEqual(saved.probability.tolist(),rows.probability.tolist())
            self.assertEqual(saved.customerID.iloc[0],"'=1")

    def test_batch_change(self):
        app=open_page("batch_prediction")
        app.checkbox[0].check().run()
        app.button[0].click().run()
        self.assertEqual(len(app.metric),5)
        app.file_uploader[0].upload("invalid.csv",services.template().replace(b"DSL",b"Unknown"),"text/csv").run()
        self.assertIn("row 2",app.error[0].value)
        self.assertFalse(app.metric)
        self.assertTrue(app.button[0].disabled)

    def test_evidence(self):
        app=open_page("model_performance")
        self.assertEqual([v.value for v in app.metric[:6]],["0.8466","0.6644","76.47%","53.16%","75.87%","0.6272"])
        app=open_page("explainable_ai")
        for name in app.radio[0].options:
            app.radio[0].set_value(name).run()
            self.assertFalse(app.exception or app.error)
        self.assertEqual(table("shap_example_contributions").groupby("example").size().tolist(),[19]*4)
        app=open_page("model_information")
        self.assertEqual(len(app.get("download_button")),1)
        self.assertIn("Model card",read(REPORT/"model_card.md"))


def setUpModule():
    import os
    import unittest
    from unittest.mock import patch
    mode = patch.dict(os.environ, CHURN_APP_MODE="local")
    mode.start()
    unittest.addModuleCleanup(mode.stop)
