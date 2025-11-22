# =====================================
# 1) IMPORTS
# =====================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
import category_encoders as ce
import shap

df = pd.read_csv("online_shoppers_intention.csv")
df = df.drop_duplicates()
print(df.info())
print(df.nunique())
for col in df.columns:
    print(f"{col} sample values:", df[col].unique()[:5])
null_pct = df.isnull().mean().sort_values(ascending=False) * 100
print("Null percentage per column:\n", null_pct)

for col in ['ProductRelated_Duration','BounceRates','ExitRates']:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5*iqr, q3 + 1.5*iqr
    outliers = ((df[col] < lower) | (df[col] > upper)).mean()*100
    print(f"{col}: {outliers:.2f}% potential outliers")

# Conversion rate by month
conv_by_month = df.groupby('Month')['Revenue'].mean().sort_values()
plt.figure(figsize=(8,4))
sns.barplot(x=conv_by_month.index, y=conv_by_month.values)
plt.title("Conversion Rate by Month")
plt.ylabel("Revenue rate")
plt.show()

df['ProductRelated_bucket'] = pd.qcut(
    df['ProductRelated'],
    q=[0, .33, .66, 1],
    labels=['Low', 'Medium', 'High']
)

bucket_map = {'Low': 0, 'Medium': 1, 'High': 2}
df['ProductRelated_bucket'] = df['ProductRelated_bucket'].map(bucket_map)
df['ProductRelated_bucket'] = df['ProductRelated_bucket'].astype(int)
df['Total_Duration'] = (
    df['Administrative_Duration'] +
    df['Informational_Duration'] +
    df['ProductRelated_Duration']
)
df['Product_Pages_per_Second'] = (
    df['ProductRelated'] / (df['ProductRelated_Duration'] + 1e-3)
)
df['High_PageValue'] = (df['PageValues'] > 0).astype(int)
df['Product_Pages_per_Second'].replace([np.inf, -np.inf], np.nan, inplace=True)
df['Product_Pages_per_Second'].fillna(df['Product_Pages_per_Second'].median(), inplace=True)
df['Product_Pages_per_Second'] = df['Product_Pages_per_Second'].clip(
    0, df['Product_Pages_per_Second'].quantile(0.99)
)

conv_by_bucket = df.groupby('ProductRelated_bucket')['Revenue'].mean()
plt.figure(figsize=(6,4))
sns.barplot(x=conv_by_bucket.index, y=conv_by_bucket.values)
plt.title("Conversion Rate vs Product-Related Bucket")
plt.ylabel("Revenue rate")
plt.show()

target = 'Revenue'
X = df.drop(columns=[target])
y = df[target].astype(int)

X_dev, X_temp, y_dev, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print("Data Shapes:")
print("Development:", X_dev.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

cat_cols = ['Month', 'VisitorType', 'Weekend']
encoder = ce.TargetEncoder(cols=cat_cols)
X_dev_enc = encoder.fit_transform(X_dev, y_dev)
X_val_enc = encoder.transform(X_val)
X_test_enc = encoder.transform(X_test)
mi = mutual_info_classif(X_dev_enc, y_dev, random_state=42)
mi_series = pd.Series(mi, index=X_dev_enc.columns).sort_values(ascending=False)
top_features = mi_series.head(12).index.tolist()
print("\nTop 12 MI Features:")
print(top_features)
X_dev_top = X_dev_enc[top_features]
X_val_top = X_val_enc[top_features]
X_test_top = X_test_enc[top_features]
xgb = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)
param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 4, 5, 6],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.9, 1.0]
}
search = RandomizedSearchCV(
    xgb,
    param_distributions=param_dist,
    scoring='roc_auc',
    n_iter=15,
    cv=3,
    verbose=1,
    n_jobs=-1,
    random_state=42,
    error_score='raise'
)
search.fit(X_dev_top, y_dev)
best_xgb = search.best_estimator_
print("\nBest Parameters:", search.best_params_)
print("Best CV AUC:", search.best_score_)

logistic = LogisticRegression(max_iter=500)
logistic.fit(X_dev_top, y_dev)
y_val_lr = logistic.predict_proba(X_val_top)[:, 1]
print("\nLogistic Regression ROC-AUC:", roc_auc_score(y_val, y_val_lr))
print(classification_report(y_val, (y_val_lr >= 0.5).astype(int)))

y_val_xgb = best_xgb.predict_proba(X_val_top)[:, 1]
print("\nXGBoost ROC-AUC:", roc_auc_score(y_val, y_val_xgb))
print(classification_report(y_val, (y_val_xgb >= 0.5).astype(int)))

explainer = shap.Explainer(best_xgb.predict, X_dev_top)
shap_values = explainer(X_val_top)
shap.plots.beeswarm(shap_values)
shap.plots.waterfall(shap_values[0])