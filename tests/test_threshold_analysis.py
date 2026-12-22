import unittest

from src.threshold_analysis import decisions, select


class ThresholdTests(unittest.TestCase):
    def test_policy(self):
        y = [0,1,0,1,1,1]
        p = [.1,.2,.3,.4,.5,.6]
        rules, curve = select(y,p)
        self.assertEqual(len(curve),91)
        self.assertEqual(rules["default"],.5)
        self.assertEqual(rules["recall75"],.4)
        for key in ["f1","f2"]:
            self.assertAlmostEqual(decisions(y,p,rules["max_"+key])[key],curve[key].max())

    def test_impact(self):
        row = decisions([0,0,1,1,1],[.2,.5,.4,.7,.9],.5)
        self.assertEqual([row[k] for k in ("tp","fp","tn","fn","contacts","contact_pct")],
                         [2,1,1,1,3,60])
        self.assertEqual(row["specificity"],.5)
        self.assertAlmostEqual(row["f2"],2/3)
        self.assertEqual(row["accuracy"],.6)
