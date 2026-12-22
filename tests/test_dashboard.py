import unittest
import pandas as pd
from streamlit.testing.v1 import AppTest
from dashboard import services as s
from dashboard.data_access import ROOT, snapshot, table, read
from dashboard.charts import segments
from src.inference import verify


class DashboardTests(unittest.TestCase):
    def test_artifacts(self):
        policy,m,a,b=snapshot()
        self.assertEqual((a,b),(5174,1869))
        self.assertEqual((policy["threshold"],m.tp,m.fn,m.contacts),(.31,286,88,538))
        self.assertEqual(verify(),s.PIN)
        self.assertEqual(table("final_business_impact").tp.tolist(),[200,286])
        with self.assertRaises(FileNotFoundError):
            read(ROOT/"reports/not_present.csv")

    def test_services(self):
        X,_=s.parse(s.template())
        result=s.predict_batch(X,pd.Series(["=1+1","0002"]))
        self.assertEqual(result.customerID.tolist(),["=1+1","0002"])
        self.assertIn(b"'=1+1",s.export(result))
        self.assertEqual(set(s.example()),set(s.schema()["categories"])|set(s.schema()["numeric"]))
        local=s.explain_one(s.example())
        self.assertEqual(local["probability"],result.probability[0])
        self.assertEqual(local["prediction"],result.prediction[0])
        self.assertEqual(len(local["original"]),19)

    def test_invalid_csv(self):
        data=s.template()
        for raw in [b"",b"bad",b"\xff",b"a,a\n1,2",b'"unclosed',data+b"x\n",
                    data.replace(b"Female",b""),data.replace(b"89.5",b"inf"),
                    data.replace(b"Female",b"Unknown"),data.replace(b"DSL",b"No"),
                    data.replace(b"gender",b"wrong"),data.replace(b"gender",b"extra,gender")]:
            with self.subTest(raw=raw[:12]),self.assertRaises(ValueError):
                s.parse(raw)

    def test_segments(self):
        data=pd.DataFrame({"Contract":["a","a","b"],"Churn":[0,1,0]})
        self.assertEqual(segments(data,"Contract").rate.tolist(),[.5,0])
        self.assertTrue(segments(data.iloc[:0],"Contract").empty)

    def test_navigation(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120).run()
        self.assertFalse(app.exception or app.error)
        for page in ["analytics","single_prediction","batch_prediction","model_performance","explainable_ai","model_information"]:
            app.switch_page(f"dashboard/views/{page}.py").run()
            self.assertFalse(app.exception or app.error,page)
            if page=="analytics":
                app.multiselect[0].set_value(["One year"]).run()
                self.assertEqual(app.metric[0].value,"1,173")
                app.button[0].click().run()
                self.assertEqual(app.metric[0].value,"5,634")
            if page=="single_prediction":
                app.button[-1].click().run()
                self.assertTrue(app.metric)
                self.assertEqual(app.metric[1].value,"31%")
            if page=="batch_prediction":
                app.file_uploader[0].upload("bad.csv",b"bad","text/csv").run()
                self.assertTrue(app.error)
                app.file_uploader[0].upload("valid.csv",s.template(),"text/csv").run()
                app.button[0].click().run()
                self.assertEqual(app.metric[0].value,"2")
                self.assertEqual(len(app.get("download_button")),3)
            self.assertFalse(app.exception or app.error,page)



def setUpModule():
    import os
    import unittest
    from unittest.mock import patch
    mode = patch.dict(os.environ, CHURN_APP_MODE="local")
    mode.start()
    unittest.addModuleCleanup(mode.stop)
