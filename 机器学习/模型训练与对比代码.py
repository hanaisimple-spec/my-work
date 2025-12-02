import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
import lightgbm as lgb
from lightgbm import early_stopping

# 1. 读取数据
df = pd.read_csv("/Users/hanasimple/PycharmProjects/pythonProject/机器学习/train_processed.csv")  # ← 修改为你本地路径
df = df[df["isDefault"].notnull()].copy()

# 2. 特征选择
features = [col for col in df.columns if col not in ["isDefault", "source", "issue_date", "earlies_credit_mon"]]
X = df[features]
y = df["isDefault"]

# 3. LightGBM 要求：将 object 类型特征转为整数
cat_cols = X.select_dtypes(include=['object']).columns.tolist()
for col in cat_cols:
    X[col], _ = pd.factorize(X[col])

# 4. 数据划分
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. One-Hot 编码（用于逻辑回归 & 随机森林）
X_all = pd.concat([X_train, X_val])
X_all_encoded = pd.get_dummies(X_all)
X_train_encoded = X_all_encoded.iloc[:len(X_train)]
X_val_encoded = X_all_encoded.iloc[len(X_train):]

# 6. Logistic Regression
log_model = LogisticRegression(max_iter=2000)
log_model.fit(X_train_encoded, y_train)
log_pred = log_model.predict_proba(X_val_encoded)[:, 1]
log_auc = roc_auc_score(y_val, log_pred)
log_fpr, log_tpr, _ = roc_curve(y_val, log_pred)

# 7. Random Forest
rf_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
rf_model.fit(X_train_encoded, y_train)
rf_pred = rf_model.predict_proba(X_val_encoded)[:, 1]
rf_auc = roc_auc_score(y_val, rf_pred)
rf_fpr, rf_tpr, _ = roc_curve(y_val, rf_pred)

# 8. LightGBM（支持类别特征）
lgb_train_set = lgb.Dataset(X_train, y_train, categorical_feature=cat_cols)
lgb_val_set = lgb.Dataset(X_val, y_val, categorical_feature=cat_cols)
params = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "max_depth": 6,
    "verbose": -1,
    "seed": 42
}
lgb_model = lgb.train(
    params,
    lgb_train_set,
    valid_sets=[lgb_train_set, lgb_val_set],
    num_boost_round=1000,
    callbacks=[early_stopping(stopping_rounds=50)]
)
lgb_pred = lgb_model.predict(X_val)
lgb_auc = roc_auc_score(y_val, lgb_pred)
lgb_fpr, lgb_tpr, _ = roc_curve(y_val, lgb_pred)
import joblib

# 9. 绘制模型对比 ROC 曲线
plt.figure(figsize=(10, 8))
plt.plot(log_fpr, log_tpr, label=f"Logistic Regression (AUC = {log_auc:.4f})")
plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC = {rf_auc:.4f})")
plt.plot(lgb_fpr, lgb_tpr, label=f"LightGBM (AUC = {lgb_auc:.4f})")
plt.plot([0, 1], [0, 1], 'k--', label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Model Comparison - ROC Curves")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_model_comparison_final.png")
plt.show()
