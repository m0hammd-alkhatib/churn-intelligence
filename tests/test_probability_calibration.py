import unittest

import numpy as np
import pandas as pd

from src.probability_calibration import calibrate, cross_calibrate, check


class CalibrationTests(unittest.TestCase):
    def test_crossfit(self):
        rng = np.random.default_rng(42)
        p = rng.uniform(size=1800)
        data = pd.DataFrame(dict(raw=p, y=rng.binomial(1,p), inner=np.arange(1800)%3))
        for method in ("raw","sigmoid","isotonic"):
            a,b = cross_calibrate(method,data,[.1,.9])
            changed = data.copy()
            changed.loc[data.inner==0,"y"] = 1-data.y[data.inner==0]
            c,_ = cross_calibrate(method,changed,[.1,.9])
            np.testing.assert_allclose(a[::3],c[::3])
            self.assertTrue((check(b) >= 0).all())
            self.assertLessEqual(b[0],b[1])

    def test_reject(self):
        for value in [-.1,1.1,np.nan,np.inf]:
            with self.assertRaises(ValueError):
                check([value])
        with self.assertRaises(ValueError):
            calibrate("isotonic",[0,1],[0,1],[.3])
