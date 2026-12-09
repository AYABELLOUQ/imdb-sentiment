# Reference baseline: TF-IDF + logistic regression

This is not one of the required architectures. It is a classical reference point that shows how much the neural models add.

**Test accuracy: 91.55 %** · F1 0.9167 · ROC-AUC 0.9721 → [`results.md`](results.md) / [`results.json`](results.json)

## Architecture
- Same cleaning and the same train/validation/test split as the neural models (`src/data.py`).
- `TfidfVectorizer`: word unigrams + bigrams, min. document frequency 2, at most 200,000 features, sublinear TF.
- `LogisticRegression` (L2-regularized). The inverse regularization strength C was chosen on the validation set from {1, 4, 16}, and the selected value was **C = 4**.

## Techniques
- Bigrams capture short negations ("not good") that a pure bag-of-words misses.
- Sublinear TF (1 + log tf) stops words repeated many times in long reviews from dominating.
- The only hyper-parameter (C) was tuned on the validation set.

## Run
```bash
python src/baseline_tfidf.py
```
