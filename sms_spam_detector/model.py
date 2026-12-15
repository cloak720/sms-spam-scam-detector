"""The classifier: word n-grams + character n-grams + rule flags -> Naive Bayes.

Labels: ham (legitimate), spam (advertising / unwanted), scam (fraud: fake KYC,
lottery, parcel, job offer, ...).
"""
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from preprocess import clean_text
from rules import RuleFeatures, rule_reasons

MODEL_PATH = Path(__file__).parent / "models" / "sms_model.joblib"
LABELS = ["ham", "spam", "scam"]


def build_pipeline(alpha=0.03, use_rules=True, rule_weight=2.0):
    parts = [
        # word unigrams and bigrams, e.g. "kyc", "account blocked"
        ("words", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                                  min_df=2, sublinear_tf=True)),
        # character 3-5 grams catch misspellings like "fr33", "acc0unt", "kyc-update"
        ("chars", TfidfVectorizer(preprocessor=clean_text, analyzer="char_wb",
                                  ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ]
    if use_rules:
        parts.append(("rules", RuleFeatures(weight=rule_weight)))
    return Pipeline([
        ("features", FeatureUnion(parts)),
        # Multinomial Naive Bayes. (ComplementNB was also tried: it ignores the
        # class priors and flagged many short, harmless messages as spam.)
        ("nb", MultinomialNB(alpha=alpha)),
    ])


def save_model(pipe, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)


def load_model(path=MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"No trained model at {path}. Run: python train.py")
    return joblib.load(path)


def explain(pipe, text, top_n=8):
    """Words / n-grams / rules that pushed this message towards its predicted class.

    For Naive Bayes the score of class c is sum_f x_f * w[c, f].
    The contribution of feature f is x_f * (w[pred, f] - w[ham, f]) when the
    prediction is spam/scam, i.e. how much f raised the score above 'ham'.
    """
    feats = pipe.named_steps["features"]
    nb = pipe.named_steps["nb"]
    x = feats.transform([text])
    names = feats.get_feature_names_out()
    classes = list(nb.classes_)
    pred = pipe.predict([text])[0]
    w = nb.feature_log_prob_
    ref = "spam" if pred == "ham" else "ham"   # for ham: what kept it away from spam
    diff = w[classes.index(pred)] - w[classes.index(ref)]
    row = x.toarray().ravel() if hasattr(x, "toarray") else np.asarray(x).ravel()
    contrib = row * diff
    order = np.argsort(contrib)[::-1]
    out = []
    for i in order[:top_n]:
        if contrib[i] <= 0:
            break
        block, feat = names[i].split("__", 1)
        out.append({"feature": feat, "type": block, "contribution": float(contrib[i])})
    return out


def predict_message(pipe, text):
    """Full result for one message: label, probabilities, reasons, top words."""
    probs = pipe.predict_proba([text])[0]
    classes = list(pipe.named_steps["nb"].classes_)
    prob_map = {c: float(p) for c, p in zip(classes, probs)}
    label = classes[int(np.argmax(probs))]
    return {
        "label": label,
        "probabilities": prob_map,
        "rule_warnings": rule_reasons(text),
        "top_features": explain(pipe, text),
    }
