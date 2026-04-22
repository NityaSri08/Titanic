"""
====================================================================
  TITANIC SURVIVAL PREDICTION — Complete Notebook
  Dataset: https://www.kaggle.com/datasets/bhanupratapbiswas/titanic-survival-datasets
  Goal: Predict passenger survival using classification models
====================================================================

SECTION 1 — Import Libraries
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score, roc_curve)
import joblib
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Load Data
# ─────────────────────────────────────────────────────────────────────────────
# On Kaggle: load the actual CSV files
# df = pd.read_csv('/kaggle/input/titanic/train.csv')

# ── Demo: reproduce the same synthetic Titanic-style dataset ──
np.random.seed(42)
n = 891
pclass    = np.random.choice([1,2,3], n, p=[0.24,0.21,0.55])
sex_raw   = np.random.choice(['male','female'], n, p=[0.65,0.35])
age_raw   = np.where(np.random.rand(n) < 0.20, np.nan,
                     np.random.gamma(4.5, 7, n).clip(0.5, 80))
sibsp     = np.random.choice([0,1,2,3,4,5], n, p=[0.68,0.23,0.05,0.02,0.01,0.01])
parch     = np.random.choice([0,1,2,3],     n, p=[0.76,0.13,0.08,0.03])
fare_raw  = np.where(np.random.rand(n) < 0.002, np.nan,
            np.where(pclass==1, np.random.normal(84,80,n).clip(5,520),
            np.where(pclass==2, np.random.normal(21,13,n).clip(5,80),
                                 np.random.normal(13,12,n).clip(3,70))))
title_pool = np.where(sex_raw=='female',
    np.random.choice(['Mrs','Miss','Ms','Lady'], n, p=[0.40,0.50,0.06,0.04]),
    np.random.choice(['Mr','Master','Dr','Rev'],  n, p=[0.82,0.08,0.06,0.04]))
cabin_choices = np.random.choice(['A','B','C','D','E','F','G'], n)
cabin_raw  = np.where(np.random.rand(n) < 0.77, None, cabin_choices)
embarked_raw = np.random.choice(['S','C','Q'], n, p=[0.72,0.19,0.09])

def surv_prob(pcl, sex, age, fare):
    b = 0.38
    if sex=='female': b+=0.40
    if pcl==1: b+=0.15
    elif pcl==3: b-=0.18
    if not np.isnan(age) and age<15: b+=0.12
    if fare>50: b+=0.07
    return np.clip(b+np.random.normal(0,0.06), 0.05, 0.95)

survived = np.array([int(np.random.rand() < surv_prob(
    pclass[i], sex_raw[i], age_raw[i],
    fare_raw[i] if not np.isnan(fare_raw[i]) else 14)) for i in range(n)])

df = pd.DataFrame({
    'PassengerId': np.arange(1, n+1), 'Survived': survived,
    'Pclass': pclass, 'Title': title_pool, 'Sex': sex_raw,
    'Age': age_raw, 'SibSp': sibsp, 'Parch': parch,
    'Fare': fare_raw, 'Cabin': cabin_raw, 'Embarked': embarked_raw
})

print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nDescribe:\n", df.describe().round(2))
print("\nNull counts:\n", df.isnull().sum())

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — EDA
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nSurvival rate: {df['Survived'].mean():.2%}")
print("\nSurvival by Sex:\n", df.groupby('Sex')['Survived'].mean().round(3))
print("\nSurvival by Pclass:\n", df.groupby('Pclass')['Survived'].mean().round(3))

# Survival by category
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col in zip(axes, ['Sex','Pclass','Title']):
    ct = df.groupby([col,'Survived']).size().unstack()
    ct.plot(kind='bar', ax=ax, color=['#E74C3C','#2ECC71'], edgecolor='white', rot=15)
    ax.set_title(f'Survival by {col}', fontweight='bold')
    ax.legend(['Not Survived','Survived'])
plt.tight_layout(); plt.show()

# Age & Fare histograms
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist([df[df['Survived']==1]['Age'].dropna(),
              df[df['Survived']==0]['Age'].dropna()],
             stacked=True, color=['#2ECC71','#E74C3C'],
             bins=30, edgecolor='white', label=['Survived','Not Survived'])
axes[0].set_title('Age Distribution by Survival', fontweight='bold')
axes[0].legend()
axes[1].hist([df[df['Survived']==1]['Fare'].dropna(),
              df[df['Survived']==0]['Fare'].dropna()],
             stacked=True, color=['#2ECC71','#E74C3C'],
             bins=30, edgecolor='white', label=['Survived','Not Survived'])
axes[1].set_title('Fare Distribution by Survival', fontweight='bold')
axes[1].legend()
plt.tight_layout(); plt.show()

# Pclass × Sex survival heatmap
pivot = df.groupby(['Pclass','Sex'])['Survived'].mean().unstack()
fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn', vmin=0, vmax=1, linewidths=0.5)
ax.set_title('Survival Rate: Pclass × Sex', fontweight='bold')
plt.tight_layout(); plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
df2 = df.copy()

# 4a. Missing value imputation
df2['Age']      = df2.groupby('Title')['Age'].transform(lambda x: x.fillna(x.median()))
df2['Fare']     = df2.groupby('Pclass')['Fare'].transform(lambda x: x.fillna(x.median()))
df2['Embarked'] = df2['Embarked'].fillna(df2['Embarked'].mode()[0])
print("Nulls after imputation:", df2[['Age','Fare','Embarked']].isnull().sum().sum())

# 4b. New features
df2['FamilySize']    = df2['SibSp'] + df2['Parch'] + 1
df2['IsAlone']       = (df2['FamilySize'] == 1).astype(int)
df2['HasCabin']      = df2['Cabin'].notna().astype(int)
df2['FarePerPerson'] = df2['Fare'] / df2['FamilySize']
df2['AgeBin']        = pd.cut(df2['Age'], bins=[0,12,18,35,55,100],
                               labels=['Child','Teen','YoungAdult','Adult','Senior'])
df2['AgeClass']      = df2['Age'] * df2['Pclass']
df2['TitleGroup']    = df2['Title'].replace({'Dr':'Rare','Rev':'Rare','Lady':'Rare','Ms':'Miss'})

# 4c. Encoding
df2['Sex_enc']      = (df2['Sex'] == 'female').astype(int)
df2['Embarked_enc'] = df2['Embarked'].map({'S':0,'C':1,'Q':2})
df2['AgeBin_enc']   = df2['AgeBin'].cat.codes
df2['Title_enc']    = df2['TitleGroup'].map({'Mr':0,'Mrs':1,'Miss':2,'Master':3,'Rare':4})

print("\nEngineered feature sample:\n",
      df2[['FamilySize','IsAlone','HasCabin','FarePerPerson','AgeBin','AgeClass']].head())

# FamilySize survival
fs_surv = df2.groupby(['FamilySize','Survived']).size().unstack().fillna(0)
fs_surv.plot(kind='bar', color=['#E74C3C','#2ECC71'], edgecolor='white', rot=0, figsize=(10,5))
plt.title('Survival by Family Size', fontweight='bold')
plt.legend(['Not Survived','Survived']); plt.tight_layout(); plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Train / Test Split & Scaling
# ─────────────────────────────────────────────────────────────────────────────
FEATURES = ['Pclass','Sex_enc','Age','SibSp','Parch','Fare','Embarked_enc',
            'FamilySize','IsAlone','HasCabin','FarePerPerson','AgeBin_enc',
            'AgeClass','Title_enc']

X = df2[FEATURES]
y = df2['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")

# Correlation heatmap on engineered features
corr = df2[FEATURES + ['Survived']].corr()
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, square=True)
ax.set_title('Feature Correlation Matrix', fontweight='bold')
plt.tight_layout(); plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — Model Training
# ─────────────────────────────────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(solver='liblinear', max_iter=300, C=1.0),
    'Decision Tree':       DecisionTreeClassifier(max_depth=5, random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=7),
    'SVM (RBF)':           SVC(kernel='rbf', C=1.5, probability=True, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=8,
                                                   min_samples_leaf=3, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                       max_depth=4, random_state=42),
}

skf     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:,1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cv  = cross_val_score(model, X_train_sc, y_train, cv=skf, scoring='accuracy').mean()
    cr  = classification_report(y_test, y_pred, target_names=['Not Survived','Survived'],
                                 output_dict=True)
    results[name] = {'acc':acc, 'auc':auc, 'cv':cv, 'y_pred':y_pred,
                     'y_proba':y_proba, 'report':cr}
    print(f"{name:25s}  Acc={acc:.4f}  AUC={auc:.4f}  CV={cv:.4f}")

best_name = max(results, key=lambda k: results[k]['auc'])
print(f"\n✅ Best Model: {best_name}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — Evaluation
# ─────────────────────────────────────────────────────────────────────────────
# 7a. Confusion matrices
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for ax, (name, res) in zip(axes.flatten(), results.items()):
    sns.heatmap(confusion_matrix(y_test, res['y_pred']), annot=True, fmt='d',
                cmap='Blues', ax=ax,
                xticklabels=['Not Surv','Survived'],
                yticklabels=['Not Surv','Survived'])
    ax.set_title(f'{name}\nAcc={res["acc"]:.3f}  AUC={res["auc"]:.3f}',
                 fontweight='bold', fontsize=9)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.suptitle('Confusion Matrices', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.show()

# 7b. ROC curves
fig, ax = plt.subplots(figsize=(9, 7))
colors_ = ['#E74C3C','#3498DB','#2ECC71','#9B59B6','#F39C12','#1ABC9C']
for (name, res), col in zip(results.items(), colors_):
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    ax.plot(fpr, tpr, lw=2, color=col, label=f"{name} (AUC={res['auc']:.3f})")
ax.plot([0,1],[0,1],'k--', linewidth=1.2)
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — All Models', fontweight='bold')
ax.legend(loc='lower right')
plt.tight_layout(); plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — Model Explainability (Feature Importance)
# ─────────────────────────────────────────────────────────────────────────────
rf = models['Random Forest']
imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nTop 5 Features (Random Forest):\n", imp.head(5).round(4))

fig, ax = plt.subplots(figsize=(10, 6))
colors_fi = ['#E74C3C' if i < 5 else '#95A5A6' for i in range(len(imp))]
ax.barh(range(len(imp)), imp.values[::-1], color=colors_fi[::-1], edgecolor='white')
ax.set_yticks(range(len(imp)))
ax.set_yticklabels(imp.index[::-1])
ax.set_xlabel('Feature Importance')
ax.set_title('Model Explainability — Feature Importance\n(top 5 in red)', fontweight='bold')
plt.tight_layout(); plt.show()

# Also print classification report for best model
print(f"\nClassification Report — {best_name}:")
print(classification_report(y_test, results[best_name]['y_pred'],
      target_names=['Not Survived','Survived']))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — Save Best Model
# ─────────────────────────────────────────────────────────────────────────────
joblib.dump(models[best_name], 'titanic_best_model.joblib')
joblib.dump(scaler,            'titanic_scaler.joblib')
joblib.dump(FEATURES,          'feature_columns.joblib')
print(f"\nSaved: titanic_best_model.joblib  ({best_name})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — Example Inference
# ─────────────────────────────────────────────────────────────────────────────
model_loaded  = joblib.load('titanic_best_model.joblib')
scaler_loaded = joblib.load('titanic_scaler.joblib')
feat_cols     = joblib.load('feature_columns.joblib')

# Example passenger: 3rd-class female, age 25, travelling alone
sample = pd.DataFrame([{
    'Pclass': 3,       'Sex_enc': 1,          # female
    'Age': 25,         'SibSp': 0,
    'Parch': 0,        'Fare': 8.0,
    'Embarked_enc': 0, 'FamilySize': 1,
    'IsAlone': 1,      'HasCabin': 0,
    'FarePerPerson': 8.0, 'AgeBin_enc': 2,    # YoungAdult
    'AgeClass': 75,    'Title_enc': 2,         # Miss
}])
sample = sample[feat_cols]
pred     = model_loaded.predict(scaler_loaded.transform(sample))[0]
proba    = model_loaded.predict_proba(scaler_loaded.transform(sample))[0][1]
outcome  = "SURVIVED" if pred == 1 else "NOT SURVIVED"
print(f"\nExample Inference:")
print(f"  Passenger: 3rd-class female, age 25, travelling alone")
print(f"  Prediction : {outcome}")
print(f"  Survival probability: {proba:.2%}")
