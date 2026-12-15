# Credit Risk Scoring with Machine Learning

Predicting a customer's credit-score class from financial and behavioural data, and comparing five modelling approaches on 100,000 records.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-337AB7) ![License](https://img.shields.io/badge/license-MIT-green)

## Business problem
Lenders approve or decline thousands of applications. Manual review is slow and inconsistent. A model that ranks applicants by credit-score class lets analysts triage faster and apply the same criteria to every case.

## Objectives
1. Clean a messy, partly missing credit dataset.
2. Compare linear, tree-based, boosted and neural models on the same split.
3. Recommend the model to take forward, with its limits.

## Dataset
Public credit-score classification dataset (Kaggle), **100,000 rows × 28 columns**: income, debts, number of loans and cards, payment delays, credit mix, occupation, payment behaviour and the target `Credit_Score` (3 classes). Source and licence: *add the Kaggle dataset link here*.

## Tools
Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · TensorFlow/Keras · seaborn · Jupyter

## Data cleaning
- Visualised missingness before and after cleaning (heatmaps, per-column counts).
- Fixed invalid values (for example negative ages) and cleaned categorical text.
- Imputed numeric gaps with the **median**; encoded categoricals.
- Scaled features and checked distributions and outliers with box plots.
- Checked class balance of the target.

## Approach
Same train/test split for every model (test set: 2,000 rows), baseline first, then hyper-parameter tuning.

| Model | Test accuracy |
|---|---|
| Logistic Regression (tuned) | 0.61 |
| **Random Forest** | **0.82** (0.81 after tuning) |
| XGBoost | 0.80 (0.81 after tuning) |
| LightGBM | compared, see notebook |
| Neural network (10 epochs) | 0.51, predicts almost one class, not recommended |

## Key insights
- Tree-based models clearly beat the linear baseline: credit behaviour is non-linear.
- Random Forest and XGBoost are within a point of each other; Random Forest is the simplest strong option.
- The neural network under-performed without scaling/architecture work and is reported as a failed experiment.

## Recommendations
Use Random Forest or XGBoost as the first-pass triage model, keep a human review for borderline classes, and monitor per-class recall rather than overall accuracy.

## Limitations and next steps
- Verify no identifier-like columns (ID, customer ID, name, SSN) are used as features, then re-run.
- Add SHAP feature importance so decisions can be explained.
- Evaluate with cross-validation and a cost-weighted metric (a wrongly approved bad loan costs more than a wrongly declined good one).

## Run it
```bash
git clone https://github.com/SamiAheer786/Credit-Risk-Scoring-ML.git
cd Credit-Risk-Scoring-ML
pip install -r requirements.txt
jupyter notebook Credit_Scoring_model_ML.ipynb
```

## Structure
```
Credit_Scoring_model_ML.ipynb   analysis notebook
requirements.txt
LICENSE
```
