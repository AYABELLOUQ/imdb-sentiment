"""Classical reference point: TF-IDF (word 1-2 grams) + logistic regression,
on exactly the same split as the neural models."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from data import clean, load_dataframe, split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

tr, va, te = split(load_dataframe(os.path.join(ROOT, "data", "IMDB Dataset.csv")))
vec = TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True)
Xtr, Xva, Xte = vec.fit_transform(tr.review), vec.transform(va.review), vec.transform(te.review)
best = max(((C, accuracy_score(va.label, LogisticRegression(C=C, max_iter=2000).fit(Xtr, tr.label).predict(Xva)))
            for C in (1, 4, 16)), key=lambda t: t[1])
clf = LogisticRegression(C=best[0], max_iter=2000).fit(Xtr, tr.label)
p = clf.predict_proba(Xte)[:, 1]
res = {"model": "tfidf_logreg", "C": best[0], "val_accuracy": round(best[1], 4),
       "test": {"accuracy": round(accuracy_score(te.label, p >= .5), 4), "f1": round(f1_score(te.label, p >= .5), 4),
                "roc_auc": round(roc_auc_score(te.label, p), 4)}}
os.makedirs(os.path.join(ROOT, "models", "baseline_tfidf"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "models", "baseline_tfidf", "results.json"), "w"), indent=2)
print(res)
