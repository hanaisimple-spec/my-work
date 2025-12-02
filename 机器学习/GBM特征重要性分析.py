import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb

# 读取数据
df = pd.read_csv("/Users/hanasimple/PycharmProjects/pythonProject/机器学习/train_processed.csv")

# 转换时间字段
df['issue_date'] = pd.to_datetime(df['issue_date'], errors='coerce')
df['earlies_credit_mon'] = pd.to_datetime(df['earlies_credit_mon'], errors='coerce')

# 提取年和月特征（避免直接用时间戳）
df['issue_year'] = df['issue_date'].dt.year
df['issue_month'] = df['issue_date'].dt.month
df['earlies_year'] = df['earlies_credit_mon'].dt.year
df['earlies_month'] = df['earlies_credit_mon'].dt.month

# 删除原始时间字段
df.drop(columns=['issue_date', 'earlies_credit_mon'], inplace=True)

# 编码类别变量
cat_cols = ['class', 'source', 'sub_class', 'work_type']
for col in cat_cols:
    df[col] = pd.factorize(df[col])[0]  # 转换为整数

# 拆分特征和标签
X_train = df.drop(columns=['isDefault'])
y_train = df['isDefault']

# 建模
lgb_model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
lgb_model.fit(X_train, y_train)

# 特征重要性提取
booster = lgb_model.booster_
importance_df = pd.DataFrame({
    'feature': booster.feature_name(),
    'importance': booster.feature_importance(importance_type='split')
}).sort_values(by='importance', ascending=False)

# 绘图
plt.figure(figsize=(10, 6))
plt.barh(importance_df['feature'][:20][::-1], importance_df['importance'][:20][::-1])
plt.xlabel("Feature Importance")
plt.title("Top 20 Feature Importances (LightGBM)")
plt.tight_layout()
plt.savefig("lightgbm_feature_importance.png")
plt.show()
