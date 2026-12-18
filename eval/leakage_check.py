"""How much of the default-prediction score comes from leakage?

Written for the December 2026 write-up. The Kaggle file Loan_Default.csv
(148,670 loans) is not in this repository, so this script has not been run
here; the README explains the leak from the notebook outputs instead.

The notebooks fill missing values with the mean (numbers) or mode (categories)
of each row's own Status group, before the train/test split. In this data
Interest_rate_spread is missing for every defaulted loan, and rate_of_interest
and Upfront_charges for almost all of them, so after that fill every defaulted
loan carries one shared value that the label put there.

Four settings, same model and same stratified split, so only the data
preparation changes:

  A  notebook preparation: Status-group fill before the split
  B  fill learned on the training part only, all columns kept
  C  as B, without the three fields that are missing for defaulted loans
  D  only "is this field missing" flags, no values at all

If A is far above C, the reported score came from the fill. If D is high,
missingness itself carries the label, and any model given those columns
learns it.

    python eval/leakage_check.py --csv path/to/Loan_Default.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

TARGET = "Status"
DROP_ALWAYS = ["ID", "year"]  # an identifier, and a single value (2019)
MISSING_FOR_DEFAULTS = ["rate_of_interest", "Interest_rate_spread", "Upfront_charges"]
SEED = 42


def split(df):
    return train_test_split(df.drop(columns=[TARGET]), df[TARGET],
                            test_size=0.2, stratify=df[TARGET], random_state=SEED)


def model(numeric, categorical):
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
         categorical),
    ])
    return make_pipeline(prep, HistGradientBoostingClassifier(random_state=SEED))


def score(name, clf, X_tr, X_te, y_tr, y_te):
    clf.fit(X_tr, y_tr)
    p = clf.predict_proba(X_te)[:, 1]
    print(f"{name:<52} ROC-AUC {roc_auc_score(y_te, p):.3f}   "
          f"PR-AUC {average_precision_score(y_te, p):.3f}   "
          f"default recall at 0.5 {recall_score(y_te, p >= 0.5):.3f}")


def columns(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    df = pd.read_csv(ap.parse_args().csv).drop(columns=DROP_ALWAYS)
    print(f"{len(df)} loans, default rate {df[TARGET].mean():.3f}")
    print("missing share among defaulted / repaid loans:")
    for c in MISSING_FOR_DEFAULTS + ["property_value", "LTV", "income", "dtir1"]:
        m = df[c].isna().groupby(df[TARGET]).mean()
        print(f"  {c:<22} {m.get(1, np.nan):.3f} / {m.get(0, np.nan):.3f}")
    print()

    # A: the notebooks' preparation, Status-group fill on the whole table
    leaky = df.copy()
    num, cat = columns(leaky.drop(columns=[TARGET]))
    for c in num:
        leaky[c] = leaky.groupby(TARGET)[c].transform(lambda s: s.fillna(s.mean()))
    for c in cat:
        leaky[c] = leaky.groupby(TARGET)[c].transform(
            lambda s: s.fillna(s.mode()[0] if not s.mode().empty else s))
    X_tr, X_te, y_tr, y_te = split(leaky)
    score("A notebook fill (by Status, before split)", model(num, cat), X_tr, X_te, y_tr, y_te)

    # B: fill learned on the training part only
    X_tr, X_te, y_tr, y_te = split(df)
    num, cat = columns(X_tr)
    score("B fill from training part, all columns", model(num, cat), X_tr, X_te, y_tr, y_te)

    # C: as B, without the fields recorded only for repaid loans
    keep = [c for c in X_tr.columns if c not in MISSING_FOR_DEFAULTS]
    num, cat = columns(X_tr[keep])
    score("C as B, without the three default-missing fields", model(num, cat),
          X_tr[keep], X_te[keep], y_tr, y_te)

    # D: missingness flags only
    flags_tr, flags_te = X_tr.isna().astype(int), X_te.isna().astype(int)
    score("D only 'is missing' flags", model(flags_tr.columns.tolist(), []),
          flags_tr, flags_te, y_tr, y_te)


if __name__ == "__main__":
    main()
