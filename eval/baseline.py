"""Simple baseline: turn text into word counts, fit a tiny linear model, test on the frozen holdout.
Run from the repo root:  python eval/baseline.py   (needs: pip install scikit-learn numpy)"""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

REPO = Path(__file__).resolve().parents[1]

def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]

train = load(REPO / "data" / "train_v5.jsonl")
test = load(REPO / "eval" / "holdout.jsonl")
X_train = [r["prompt"] for r in train]
y_train = [r["completion"] for r in train]
X_test = [r["prompt"] for r in test]
y_test = [r["label"] for r in test]

# 1) Turn each text into numbers: how important is each word or word pair in it?
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True)
A_train = vec.fit_transform(X_train)   # learn the vocabulary from TRAINING text only
A_test = vec.transform(X_test)         # reuse that vocabulary on the test text

# 2) Fit a simple model: one weight per word per label.
model = LogisticRegression(max_iter=2000, class_weight="balanced")
model.fit(A_train, y_train)
labels = [str(c) for c in model.classes_]

# 3) Score it on data it has never seen, and on its own training data for comparison.
pred_train = model.predict(A_train)
pred_test = model.predict(A_test)
print("Accuracy on training data:", round(float(np.mean(pred_train == np.array(y_train))), 3))
print("Accuracy on holdout      :", round(float(np.mean(pred_test == np.array(y_test))), 3))
print()
print(classification_report(y_test, pred_test, labels=labels, digits=3, zero_division=0))
print("Rows = true label, columns = predicted label")
print(labels)
print(confusion_matrix(y_test, pred_test, labels=labels))

# 4) Look inside: which words push the model toward each label?
names = np.array(vec.get_feature_names_out())
print()
for i, label in enumerate(labels):
    top = names[np.argsort(model.coef_[i])[-10:][::-1]]
    print(label, "->", ", ".join(top))

for r, p in zip(test, pred_test):
    if p != r["label"]:
        print(r["label"], "->", p, "|", r["prompt"][:100].replace("\n", " "))
