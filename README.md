<div align="center">

# 🏦 Loan Default Risk, and Why the Numbers Were Too Good

### Predicting mortgage default and explaining risk per credit band, then finding the leak behind a 0.95

<img src="https://img.shields.io/badge/TensorFlow-dense%20network-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow dense network"> <img src="https://img.shields.io/badge/scikit--learn-tree%2C%20KNN%2C%20RF-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn tree, KNN, RF"> <img src="https://img.shields.io/badge/Loans-148%2C670-0EA5E9?style=for-the-badge" alt="Loans 148,670"> <img src="https://img.shields.io/badge/Streamlit-app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit app">

[Journey](docs/JOURNEY.md)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| A single credit score hides why a borrower is risky, so neither lender nor borrower knows what to change | Team notebooks: default classifiers (tree, KNN, dense network) and per-credit-band random forests that rank the drivers of risk | Reported: accuracy **0.95**, recall **0.98** (majority baseline 0.755)<br>Re-reading found a **leak**: gaps were filled using the default label itself |

| | |
|---|---|
| Context | Team project, Hongik University, September to December 2024 |
| My role | Analysis and modelling with the team; this repository collects the team's notebooks (the classification notebook ran on a teammate's machine) |
| Demo | Streamlit app at hongik1.streamlit.app (as listed in my earlier profile) |
| Stack | pandas, scikit-learn, TensorFlow, klib, yellowbrick, Streamlit |

## 📌 Overview

A team project that predicts whether a mortgage loan defaults, groups borrowers by credit score and builds a per-group model, and served the result in a Streamlit app.
The data is the public Kaggle Loan Default table: 148,670 loans from 2019 with 34 columns, about a quarter of them defaulted.

The notebooks report a neural network with **accuracy 0.95 and default recall 0.98** (threshold 0.3).
Re-reading them for this write-up shows that this number comes from the data preparation, not from the borrowers: missing values were filled with the average of each loan's own outcome group before the split, and the three fields that are missing for defaulted loans then point straight at the label.
The per-credit-group random forests, which skip that step, reach **accuracy 0.88 with default recall 0.54**, against 0.76 for always predicting "no default".

## 💡 Why this exists

> 💳 *Two borrowers, same credit score. One defaults. The score cannot say why, and it cannot tell the other one what to fix.*

Credit scoring decides who gets a loan and at what price, and a single number hides the reasons. We wanted two things a lender and a borrower could both use: **a default prediction, and a breakdown of which factors (loan-to-value, debt-to-income, property value) drive risk in each credit band**, so that a low-score borrower could be told what to improve.

**The twist:** the model scored 0.95, and the more interesting result turned out to be why.

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    D[("🏠 Loan_Default.csv<br/>148,670 loans")]:::store --> C["🧹 Clean<br/>drop ID and year"]:::rule
    C --> F["⚠️ Fill gaps by outcome group<br/>the leak"]:::warn
    F --> P["📐 Log, scale, PCA to 4"]:::rule
    P --> M["🤖 Tree, KNN, dense network"]:::ai
    C --> K["🧩 K-means on credit score<br/>Low, Medium, High"]:::ai
    K --> RF["🌲 Random forest per band<br/>importances for advice"]:::ai
    M & RF --> APP["📱 Streamlit app"]:::out
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Drop `ID`, `year` (all 2019) and, in the classifier, `Interest_rate_spread` | Keep every column | No information, or empty for every defaulted loan |
| PCA of five financial fields to four components, plus age | All 30 columns | Few, uncorrelated inputs for the network (VIF checked first) |
| Compare a decision tree, k-nearest neighbours and a small dense network | One model | Different model families as a check on each other |
| Pick the network threshold for default recall | Default 0.5 | Missing a default costs more than a false alarm |
| K-means on credit score into Low, Medium and High, one random forest per group | One global model | Risk factors could differ between credit bands, and per-group importances feed the advice |

## 🚀 Quick start

    pip install pandas numpy scikit-learn tensorflow klib yellowbrick seaborn
    # download Loan_Default.csv from Kaggle and set the paths in the notebooks
    python eval/leakage_check.py --csv path/to/Loan_Default.csv

## 📊 Evaluation

> [!WARNING]
> Missing values were filled separately for defaulted and repaid loans. After the fill, `rate_of_interest` and `Upfront_charges` carry the label (mutual information **0.553** and **0.552**, against 0.203 for debt-to-income), which explains much of the 0.95.

### What the notebooks report

| Model (test part of a 50/50 split, 74,335 loans) | Accuracy | Default recall | Default precision |
|---|---|---|---|
| Always "no default" | 0.755 | 0.00 | |
| k-nearest neighbours, k = 2 | 0.91 | 0.74 | 0.87 |
| Decision tree, balanced classes | 0.92 | 0.82 | 0.83 |
| Dense network, threshold 0.3 | 0.95 | 0.98 | 0.85 |
| Dense network, threshold 0.5 | 0.96 | 0.95 | 0.89 |

### Why the network's score is not real

The notebook's own outputs show the mechanism:

1. `Interest_rate_spread` has a value for 112,031 repaid loans and **0** defaulted loans, and `Upfront_charges` for only 153 defaulted ones. `rate_of_interest` is missing for 36,439 loans, about as many as there are defaults. In this data, these fields are recorded for loans that kept running.
2. The notebook fills each numeric gap with the mean of the loan's own `Status` group, on the full table, before splitting. Nearly every defaulted loan therefore receives one shared `rate_of_interest`, chosen by its label.
3. Mutual information after the fill ranks `rate_of_interest` (0.553) and `Upfront_charges` (0.552) far above every real borrower attribute (debt-to-income 0.203, loan-to-value 0.181).
4. `rate_of_interest` is one of the five inputs of the network's PCA, so the network reads the label through it.

At prediction time a new applicant has no outcome group, so this signal does not exist, and the 0.95 cannot carry over to the Streamlit app.

### What the honest models show

The credit-group notebook does not use the group fill, and its features (credit score, loan-to-value, debt-to-income and four categories) do not include the three default-missing fields.

| Credit group | Accuracy | Default recall | Default precision | Default rate |
|---|---|---|---|---|
| Low | 0.88 | 0.54 | 0.92 | 24.0 % |
| Medium | 0.88 | 0.55 | 0.92 | 24.5 % |
| High | 0.87 | 0.53 | 0.92 | 24.9 % |

Two findings follow.
The real signal is moderate: about half the defaults are caught, at high precision.
And the credit groups do not separate risk at all: the default rate is the same in every band, slightly higher in the high-score group, and the three forests rank the same features first (loan-to-value about 0.41, debt-to-income 0.23, credit score 0.15).
In this dataset, credit score barely relates to default, so the per-group design adds nothing over one model.

The risk-score notebook fits a linear regression of a composite score on seven features and reaches R² of **minus 0.0002**, so its feature weights carry no information either.

### The check to run

`eval/leakage_check.py` keeps the model and a stratified split fixed and changes only the preparation: the notebook's group fill, a fill learned on the training part only, the same without the three default-missing fields, and missingness flags alone.
The Kaggle file is not in this repository and the script has not been run here (only a smoke test on synthetic rows); no number from it is claimed.

### Limitations

- `LTV` and `property_value` are also missing more often for some loans; how far their missingness tracks the label is something the check above measures.
- Single split, no cross-validation, accuracy as the headline on imbalanced data.

## 🔭 What came next

1. Run `leakage_check.py` and report setting C (no group fill, no default-missing fields) as the model's real score, with ROC-AUC and PR-AUC instead of accuracy.
2. Replace the credit-score bands with groups that actually differ in default rate, for example by loan-to-value and debt-to-income, which carry most of the signal.
3. Calibrated probabilities and a threshold chosen on cost, before any app shows a prediction to a borrower.

This project is where I learned to check the data preparation before the model; the same check found a validation-on-training-data problem later in [the food recognition project](https://github.com/chaechae618/2025_1_Food_recommendation_service).

## 🗂️ Repository layout

| Path | Contents |
|---|---|
| `Risk Classification Final.ipynb` | Cleaning, feature analysis, PCA, decision tree, KNN, dense network |
| `credit_score_clustering_ (5).ipynb` | Credit-score K-means and per-group random forests, prediction function |
| `Risk Score.ipynb` | Composite risk score and linear weights |
| `eval/leakage_check.py` | Four preparations, one model: how much of the score is leakage |
| `docs/JOURNEY.md` | How the project developed |

## 🧠 What I learned

An imputation step can carry the label into the features as effectively as a label column.
When one model is far ahead of the others on tabular data, the first question is what that model sees that the others do not.
