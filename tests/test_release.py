"""Phase 09 regression tests. No individual holdout data."""
import io
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy.special import expit
from streamlit.testing.v1 import AppTest

from dashboard import charts, services as s
from dashboard.data_access import ROOT, FINAL, read, table, training
from src.inference import Predictor


def page(name):
    app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=120).run()
    return app.switch_page("dashboard/views/"+name+".py").run()


class PortableChecks(unittest.TestCase):
    def test_threshold_without_artifacts(self):
        model = Predictor.__new__(Predictor)
        model.names = list(s.example())
        model.threshold = .31
        model.pipeline = Mock(classes_=[1, 0])
        values = np.array([np.nextafter(.31, 0), .31, np.nextafter(.31, 1)])
        model.pipeline.predict_proba.return_value = np.column_stack([values, 1-values])
        result = model.batch(pd.DataFrame([s.example()]*3))
        self.assertEqual(result.prediction.tolist(), [0, 1, 1])
        np.testing.assert_array_equal(result.probability, values)
        model.pipeline.fit.assert_not_called()

    def test_identifier_export(self):
        ids = ["=1", " +1", "-3", "@x", "\tX", "\rX", "\nX", "\ufeff=2", "0007", 'a,"b']
        saved = pd.read_csv(io.BytesIO(s.export(pd.DataFrame({"customerID": ids}))), dtype=str)
        self.assertEqual(saved.customerID.tolist(), ["'"+x for x in ids[:8]] + ids[8:])

    def test_distribution_alignment(self):
        data = pd.DataFrame({"tenure":[0, 2, 5, 6, 70], "Churn":[0, 1, 1, 0, 0]})
        with patch.object(charts, "display") as display:
            charts.distribution(data, "tenure")
        left, right = display.call_args.args[0].data
        np.testing.assert_array_equal(left.customdata, right.customdata)
        self.assertEqual((sum(left.y), sum(right.y)), (3, 2))


class ReleaseChecks(unittest.TestCase):
    def test_bundle(self):
        policy = read(FINAL/"decision_policy.json")
        meta = read(FINAL/"model_metadata.json")
        model = Predictor()
        self.assertEqual((model.freeze, policy["version"], meta["version"], model.threshold),
                         (s.PIN, "1.0.0", "1.0.0", .31))
        self.assertEqual(len(model.names), 19)
        self.assertEqual(set(model.names), set(s.example()))
        self.assertEqual(model.pipeline[0].get_feature_names_out().tolist(), meta["transformed"])
        self.assertEqual(len(meta["transformed"]), 46)
        self.assertEqual(model.pipeline.classes_.tolist(), [0, 1])

    def test_invalid_single(self):
        model = Predictor()
        for key, value in [("SeniorCitizen", True), ("SeniorCitizen", 2), ("SeniorCitizen", .5),
                           ("TotalCharges", -1), ("MonthlyCharges", np.inf), ("tenure", 1.3),
                           ("gender", None), ("Contract", "unknown"), ("InternetService", "No"),
                           ("PhoneService", "No"), ("extra", 1)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                model.single({**s.example(), key:value})
        with self.assertRaises(ValueError):
            model.single({k:v for k,v in s.example().items() if k!="Partner"})

    def test_csv_limits_and_privacy(self):
        raw = s.template()
        header, first, second = raw.splitlines()
        for data, name, error in [
            (raw, "bad.txt", "csv"), (header, "a.csv", "one customer"),
            (b"a"*(s.MAX_BYTES+1), "a.csv", "2 MiB"),
            (header+b"\n"+(first+b"\n")*5001, "a.csv", "5,000"),
            (raw.replace(b"60.0", b"private-value"), "a.csv", "row 2"),
            (header+b"\n"+first+b"\n"+second.replace(b"Female,0,", b"Female,2,"), "a.csv", "row 2")]:
            with self.subTest(name=name, error=error), self.assertRaisesRegex(ValueError,error) as caught:
                s.parse(data,name)
            self.assertNotIn("private-value",str(caught.exception))

    def test_reordered_batches(self):
        model = Predictor()
        expected = [model.single(s.example(x))["probability"] for x in (False, True)]
        for profiles in [[0], [1,1], [0,0], [1,0]*2500]:
            records = pd.DataFrame([s.example(i) for i in profiles])
            records["customerID"] = [f"T{i}" for i in range(len(records))]
            frame, ids = s.parse(records.iloc[:,::-1].to_csv(index=False).encode(),"INPUT.CSV")
            result = s.predict_batch(frame, ids)
            self.assertEqual(result.customerID.tolist(), records.customerID.tolist())
            self.assertEqual(result.probability.tolist(), [expected[i] for i in profiles])
            self.assertEqual(s.review_rows(result,"Flagged").Row.tolist(),
                             [i for i,x in enumerate(profiles,1) if x==0])

    def test_profile_roundtrip(self):
        app = page("single_prediction")
        self.assertEqual(len(app.selectbox)+len(app.number_input),19)
        for field in ["PhoneService","InternetService"]:
            app.selectbox(key="profile_"+field).select("No").run()
        app.button[-1].click().run()
        self.assertTrue(app.metric)
        app.selectbox(key="profile_PhoneService").select("Yes").run()
        self.assertFalse(app.selectbox(key="profile_MultipleLines").disabled)
        self.assertFalse(app.metric)
        app.button[0].click().run()
        for _ in range(2):
            app.button[-1].click().run()
            self.assertFalse(app.exception or app.error)
            self.assertEqual([m.value for m in app.metric], ["69.10%","31%","1.0.0"])
            result=app.session_state["assessment"][1]
            margin=result["expected"]+sum(result["original"].values())
            self.assertAlmostEqual(expit(margin),result["probability"],places=5)
            self.assertEqual(result["unit"],"churn log-odds")
        app.button[2].click().run()
        self.assertFalse(app.metric)

    def test_filters(self):
        data=training()
        app=page("analytics")
        for key in ["tenure","MonthlyCharges"]:
            for side in ["min","max"]:
                self.assertEqual(app.number_input(key=f"filter_{side}_{key}").value,getattr(data[key],side)())
        for key in ["Contract","InternetService","PaymentMethod"]:
            choice=data[key].iloc[0]
            app.multiselect(key="filter_"+key).set_value([choice]).run()
            self.assertEqual(app.metric[0].value,f"{data[key].eq(choice).sum():,}")
            app.button[0].click().run()
        app.selectbox(key="filter_senior").select("Yes").run()
        self.assertEqual(app.metric[0].value,f"{data.SeniorCitizen.eq(1).sum():,}")
        app.button[0].click().run()
        app.number_input(key="filter_max_tenure").set_value(0).run()
        d=data[data.tenure==0]
        self.assertTrue(app.warning)
        self.assertEqual(app.metric[0].value,f"{len(d):,}")
        self.assertEqual(app.metric[1].value,f"{d.Churn.mean():.2%}")
        self.assertEqual(app.dataframe[0].value.Churned.sum(),d.Churn.sum())
        app.button[0].click().run()
        app.number_input(key="filter_min_MonthlyCharges").set_value(80.).run()
        self.assertEqual(app.metric[0].value,f"{data.MonthlyCharges.ge(80).sum():,}")
        app.multiselect[0].set_value(["One year"]).run()
        subset=data[data.MonthlyCharges.ge(80)&data.Contract.eq("One year")]
        self.assertEqual(app.metric[0].value,f"{len(subset):,}")
        self.assertEqual(app.metric[2].value,f"{subset.tenure.mean():.1f} mo")
        self.assertEqual(app.metric[3].value,f"{subset.MonthlyCharges.mean():.2f}")
        fig=json.loads(app.get("plotly_chart")[0].proto.spec)
        self.assertAlmostEqual(fig["layout"]["shapes"][0]["x0"],data.Churn.mean())
        self.assertAlmostEqual(fig["data"][0]["x"][0],subset.Churn.mean())

    def test_evaluation_tables(self):
        app=page("model_performance")
        m=table("final_test_metrics")
        for col in ["tp","fp","tn","fn"]:
            self.assertEqual(m[col].tolist(),table("final_confusion_matrices")[col].tolist())
        self.assertEqual(app.dataframe[0].value.Flagged.tolist(),m.contacts.tolist())
        self.assertEqual(app.dataframe[1].value.Precision.iloc[2],"Undefined")
        self.assertEqual(app.dataframe[1].value.Recall.tolist(),["86.32%","5.56%","0.00%"])
        self.assertEqual(app.dataframe[2].value.Customers.sum(),1409)
        self.assertEqual(len(app.dataframe[3].value),len(table("final_bootstrap").query("threshold==0.31")))
        self.assertEqual(len(app.dataframe[4].value),len(table("model_comparison")))
        self.assertEqual(len(app.dataframe[6].value),table("final_search_results").candidate.nunique())
        for choice in table("subgroup_evaluation").feature.unique():
            app.selectbox[0].select(choice).run()
            self.assertEqual(app.dataframe[1].value.Customers.sum(),1409)

    def test_global_and_waterfalls(self):
        app=page("explainable_ai")
        for count in [10,19]:
            if count==19:
                app.toggle[0].set_value(True).run()
            bars=json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
            expected=table("shap_original_importance").importance.nlargest(count)
            np.testing.assert_allclose(bars["x"],expected)
        for option in app.radio[0].options:
            app.radio[0].set_value(option).run()
            trace=json.loads(app.get("plotly_chart")[1].proto.spec)["data"][0]
            self.assertEqual(trace["measure"][-1],"total")
            self.assertEqual(app.metric[0].value,f"{expit(sum(trace['x'])):.2%}")

    def test_download_payloads(self):
        import streamlit as st
        with patch.object(st, "download_button", wraps=st.download_button) as download:
            app=page("analytics")
            app.multiselect[0].set_value(["One year"]).run()
            payload=download.call_args.args[1]
            rows=pd.read_csv(io.BytesIO(payload))
            self.assertEqual(rows.Segment.tolist(), ["One year"])
            self.assertEqual(rows.Customers.tolist(), [1173])
            self.assertEqual(rows.Churned.tolist(), [130])
            self.assertAlmostEqual(rows["Observed Churn Rate"].iloc[0],130/1173)
            self.assertNotIn("customerID",rows.columns)
            app.switch_page("dashboard/views/model_information.py").run()
            self.assertEqual(download.call_args.args[1],read(ROOT/"reports/model_card.md"))

    def test_session_results_are_private(self):
        first=page("batch_prediction")
        first.checkbox[0].check().run()
        first.button[0].click().run()
        self.assertEqual(first.metric[0].value,"2")
        second=page("batch_prediction")
        self.assertFalse(second.metric)
        self.assertNotIn("batch_result",second.session_state)
        first.file_uploader[0].upload("new.csv",s.template().splitlines()[0]+b"\n"+s.template().splitlines()[1],"text/csv").run()
        self.assertFalse(first.exception or first.error or first.metric)
        first.button[0].click().run()
        self.assertEqual(first.metric[0].value,"1")


def setUpModule():
    import os
    import unittest
    from unittest.mock import patch
    mode = patch.dict(os.environ, CHURN_APP_MODE="local")
    mode.start()
    unittest.addModuleCleanup(mode.stop)
