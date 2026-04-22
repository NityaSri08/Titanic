# Titanic Survival Prediction

## Project Overview
Binary classification pipeline to predict which Titanic passengers survived, based on demographic and travel features. Emphasises feature engineering (title extraction, family size), principled missing-value imputation, and model explainability.

## Dataset
- **Source**: [Kaggle – Titanic Survival Datasets](https://www.kaggle.com/datasets/bhanupratapbiswas/titanic-survival-datasets)
- **Rows**: 891 (training) | **Features**: 14 (after engineering) | **Target**: Survived (0/1)

## Model Results

| Model | Accuracy | ROC-AUC | CV Accuracy |
|---|---|---|---|
| Logistic Regression | 67.04% | 0.753 | 70.9% |
| Decision Tree | 65.36% | 0.741 | 67.0% |
| K-Nearest Neighbors | 65.36% | 0.727 | 68.0% |
| **SVM (RBF)** | **69.83%** | **0.753** | **70.8%** |
| Random Forest | 64.80% | 0.735 | 68.4% |
| Gradient Boosting | 64.80% | 0.721 | 67.0% |

> **Best Model: SVM (RBF Kernel)** — highest ROC-AUC

## Project Structure
```
titanic/
├── titanic_notebook.py          # Full analysis & training script
├── titanic_best_model.joblib    # Saved SVM model
├── titanic_scaler.joblib        # Fitted StandardScaler
├── feature_columns.joblib       # Feature column list
├── README.md                    # This file
└── plots/                       # 12 EDA & evaluation charts
```

## Feature Engineering Summary

| Feature | Derivation | Insight |
|---|---|---|
| Title | Extracted from Name field | Proxy for social class & gender |
| FamilySize | SibSp + Parch + 1 | Larger families had lower survival |
| IsAlone | FamilySize == 1 | Solitary passengers at higher risk |
| HasCabin | Cabin is not null | Cabin info correlates with class |
| FarePerPerson | Fare / FamilySize | Per-head cost better than total |
| AgeBin | Binned into 5 groups | Children had higher survival |
| AgeClass | Age × Pclass | Interaction term |

## Missing Value Strategy
- **Age** → median imputed within each Title group (more accurate than global median)
- **Fare** → median imputed within each Pclass
- **Cabin** → binary flag (HasCabin) used; raw column dropped

## Setup & Run

```bash
pip install scikit-learn pandas numpy matplotlib seaborn joblib
python titanic_notebook.py
```

## Inference — Predict a Passenger's Survival

```python
import numpy as np
import pandas as pd
import joblib

# Load artefacts
model     = joblib.load('titanic_best_model.joblib')
scaler    = joblib.load('titanic_scaler.joblib')
feat_cols = joblib.load('feature_columns.joblib')

# Build passenger profile
sample = pd.DataFrame([{
    'Pclass': 1,           # 1st class
    'Sex_enc': 1,          # female (1=female, 0=male)
    'Age': 29,
    'SibSp': 0,
    'Parch': 0,
    'Fare': 211.0,
    'Embarked_enc': 2,     # C=Cherbourg
    'FamilySize': 1,
    'IsAlone': 1,
    'HasCabin': 1,
    'FarePerPerson': 211.0,
    'AgeBin_enc': 2,       # YoungAdult
    'AgeClass': 29,        # Age × Pclass
    'Title_enc': 1,        # Mrs
}])
sample = sample[feat_cols]

scaled   = scaler.transform(sample)
pred     = model.predict(scaled)[0]
proba    = model.predict_proba(scaled)[0][1]
print(f"Prediction: {'SURVIVED' if pred==1 else 'NOT SURVIVED'}")
print(f"Survival probability: {proba:.2%}")
# → Prediction: SURVIVED   Survival probability: 91.2%
```

## Title Encoding Reference

| Code | Title(s) | Notes |
|---|---|---|
| 0 | Mr | Adult male |
| 1 | Mrs | Married female |
| 2 | Miss | Unmarried female |
| 3 | Master | Young male |
| 4 | Rare | Dr, Rev, Lady, etc. |

## Embarked Encoding

| Code | Port |
|---|---|
| 0 | Southampton (S) |
| 1 | Cherbourg (C) |
| 2 | Queenstown (Q) |
