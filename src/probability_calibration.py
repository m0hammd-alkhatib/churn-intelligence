"""Calibrate inner OOF scores. Outer labels are never calibration inputs."""
import numpy as np
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def check(p):
    if not np.isfinite(p).all() or np.min(p) < 0 or np.max(p) > 1:
        raise ValueError("Invalid probability")
    return np.asarray(p, dtype=float)


def calibrate(method, y, p, new):
    p, new = check(p), check(new)
    if method == "raw":
        return new
    if method == "sigmoid":
        def odds(x):
            return logit(np.clip(x, 1e-6, 1-1e-6)).reshape(-1, 1)
        model = LogisticRegression(random_state=42, solver="lbfgs", max_iter=1000)
        return check(model.fit(odds(p), y).predict_proba(odds(new))[:, 1])
    if method != "isotonic" or len(p) < 1000:
        raise ValueError("Unknown method or insufficient calibration rows")
    return check(IsotonicRegression(out_of_bounds="clip").fit(p, y).predict(new))


def cross_calibrate(method, inner, new):
    # Threshold selection uses scores cross-fitted by inner validation group.
    result = np.empty(len(inner))
    for group in inner.inner.unique():
        mask = inner.inner == group
        fit = inner.loc[~mask]
        result[mask] = calibrate(method, fit.y, fit.raw, inner.raw[mask])
    return result, calibrate(method, inner.y, inner.raw, new)


def quality(y, p):
    p = check(p)
    return dict(ap=average_precision_score(y,p), auc=roc_auc_score(y,p),
                brier=brier_score_loss(y,p), logloss=log_loss(y,p))
