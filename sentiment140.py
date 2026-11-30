"""Shared code for the Sentiment140 notebook: text cleaning, custom models, loading and prediction.

Command-line use (after the notebook has saved sentiment140_models.joblib):
    python sentiment140.py "I love this" "worst day ever"
    python sentiment140.py --model "Logistic Regression" "not bad at all"
"""
import html
import re
import warnings

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

URL_RE  = re.compile(r"(https?://\S+|www\.\S+)")
USER_RE = re.compile(r"@\w+")
REP_RE  = re.compile(r"(.)\1{2,}")
WS_RE   = re.compile(r"\s+")


def clean_tweet(t: str) -> str:
    """Light normalisation following Go et al. (2009)."""
    t = html.unescape(str(t)).lower()
    t = URL_RE.sub(" URL ", t)
    t = USER_RE.sub(" USER ", t)
    t = REP_RE.sub(r"\1\1", t)
    return WS_RE.sub(" ", t).strip()


class NBLogReg(BaseEstimator, ClassifierMixin):
    """Logistic regression on Naive-Bayes-scaled features (NB-SVM / NB-LR, Wang & Manning 2012)."""

    def __init__(self, C=10.0, alpha=1.0, max_iter=30):
        self.C, self.alpha, self.max_iter = C, alpha, max_iter

    def fit(self, X, y):
        y = np.asarray(y)
        p = self.alpha + np.asarray(X[y == 1].sum(axis=0)).ravel()
        q = self.alpha + np.asarray(X[y == 0].sum(axis=0)).ravel()
        self.r_ = np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)
        self.clf_ = LogisticRegression(C=self.C, solver="saga", max_iter=self.max_iter)
        self.clf_.fit(self._scale(X), y)
        self.classes_ = self.clf_.classes_
        return self

    def _scale(self, X):
        return sparse.csr_matrix(X.multiply(self.r_))

    def decision_function(self, X):
        return self.clf_.decision_function(self._scale(X))

    def predict_proba(self, X):
        return self.clf_.predict_proba(self._scale(X))

    def predict(self, X):
        return self.clf_.predict(self._scale(X))


class SoftVote:
    """Averages predict_proba of already-fitted models."""

    def __init__(self, models):
        self.models = models

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class Stacked:
    """Stacking: a logistic regression that learns how much to trust each already-fitted model.

    Its inputs are the log-odds of each model's P(positive). Fit it on held-out data.
    """

    def __init__(self, models, meta):
        self.models, self.meta = models, meta

    def _z(self, X):
        p = np.clip(np.column_stack([m.predict_proba(X)[:, 1] for m in self.models]), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def fit(self, X, y):
        self.meta.fit(self._z(X), y)
        return self

    def predict_proba(self, X):
        return self.meta.predict_proba(self._z(X))

    def predict(self, X):
        return self.meta.predict(self._z(X))


class PlattScaled:
    """Gives a margin classifier (LinearSVC, SGD) calibrated probabilities (Platt, 1999).

    Fit it on held-out data. predict() is still the wrapped model's own decision, so accuracy
    is unchanged; only predict_proba() is added.
    """

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        s = self.model.decision_function(X).reshape(-1, 1)
        self.cal_ = LogisticRegression(C=1e4).fit(s, y)
        self.classes_ = self.cal_.classes_
        return self

    def predict_proba(self, X):
        return self.cal_.predict_proba(self.model.decision_function(X).reshape(-1, 1))

    def predict(self, X):
        return self.model.predict(X)


def label_from_proba(p, band=(0.4, 0.6)):
    """'positive' / 'negative', or 'uncertain' when P(positive) falls inside the band."""
    if band[0] < p < band[1]:
      return "low confidence"
    return "positive" if p >= 0.5 else "negative"


def load_bundle(path="sentiment140_models.joblib"):
    import joblib
    import sklearn
    bundle = joblib.load(path)
    saved = bundle.get("versions", {}).get("scikit-learn")
    if saved and saved != sklearn.__version__:
        warnings.warn(f"Models were saved with scikit-learn {saved} but {sklearn.__version__} is "
                      f"installed; install the saved version (see requirements.txt) if loading fails.")
    return bundle


def predict_texts(bundle, texts, model_name=None, band=None):
    """Return a list of (label, P(positive)) for raw texts, using the best classical model by default."""
    name = model_name or bundle["best_classical"]
    band = band or bundle.get("uncertain_band", (0.4, 0.6))
    X = bundle["vectorizer"].transform([clean_tweet(t) for t in texts])
    p = bundle["proba_models"][name].predict_proba(X)[:, 1]
    return [(label_from_proba(v, band), float(v)) for v in p]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Predict tweet sentiment with the saved Sentiment140 models.")
    ap.add_argument("texts", nargs="+", help="one or more texts to classify")
    ap.add_argument("--model-file", default="sentiment140_models.joblib")
    ap.add_argument("--model", default=None, help="model name (default: best classical model)")
    args = ap.parse_args()
    b = load_bundle(args.model_file)
    print(f"model: {args.model or b['best_classical']}")
    for text, (label, p) in zip(args.texts, predict_texts(b, args.texts, args.model)):
        print(f"{label:<9}  P(positive)={p:.2f}  {text}")
