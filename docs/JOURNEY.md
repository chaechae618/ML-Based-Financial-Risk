# How the loan default project developed

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Data (September 2024) | Which public data has loans and outcomes? | Kaggle Loan Default, 148,670 loans, about a quarter defaulted | Clean it |
| 2. Missing values | How to fill large gaps? | Fill by outcome group; `Interest_rate_spread` dropped as empty for defaults | Choose features |
| 3. Features | Which fields carry risk? | Mutual information and VIF; five financial fields compressed by PCA | Compare models |
| 4. Models | Which family? | Tree 0.92, KNN 0.91, network 0.95 accuracy with 0.98 default recall | Explain risk by credit band |
| 5. Credit bands | Do risk factors differ by band? | Per-band forests at 0.88, same default rate and importances in every band | Build the app |
| 6. App (December 2024) | How would a borrower use it? | Streamlit prediction with band and risk factors | Present |
| 7. Review (December 2026) | Is the 0.95 real? | No: the group fill put the label into `rate_of_interest` | Rerun with the fill learned on training data only |

## 1. Choosing the data

We needed loans with known outcomes and borrower attributes, and the Kaggle Loan Default table had both at a useful size.
The `year` column held only 2019 and `ID` was an index, so both were dropped.

## 2. The missing values

Several fields had large gaps, and the gaps were uneven: `Interest_rate_spread` existed for no defaulted loan at all, `Upfront_charges` for only 153.
We dropped the spread and, to keep the other columns, filled each gap with the mean or mode of the loan's outcome group, on the reasoning that defaulted and repaid loans differ.
That reasoning is exactly what makes the fill a leak, but we did not see it at the time.

## 3. Features and models

Correlation and VIF showed no strong collinearity among property value, loan-to-value, income, debt-to-income and interest rate; PCA reduced them to four components, and age was added.
On a 50/50 split the decision tree reached 0.92 accuracy, k-nearest neighbours 0.91 and a four-layer dense network 0.95, with default recall 0.98 at threshold 0.3, which we chose because a missed default costs more than a false alarm.

## 4. Credit bands

To turn prediction into advice, we split borrowers into Low, Medium and High credit-score bands with K-means and trained a random forest per band, reading feature importances as each band's risk drivers.
All three bands came out alike: about 0.88 accuracy, about half the defaults caught, and loan-to-value then debt-to-income as the top factors.

## 5. Looking back

For this write-up I read the notebooks again from their outputs.
The gap between the network (0.95) and the band forests (0.88) is not about the model: the network's inputs include `rate_of_interest`, which after the group fill holds one shared value for nearly every defaulted loan, and its mutual information with the label (0.553) dwarfs every real attribute.
The band forests never used that fill, and their default rate is the same in every band, which means credit score in this data says little about default.
A script that measures the leak in four settings is now in `eval/`; it needs the Kaggle file to run.
