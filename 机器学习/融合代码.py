import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
import lightgbm as lgb
import matplotlib.pyplot as plt

# 数据加载
train_df = pd.read_csv("train_public.csv")
internet_df = pd.read_csv("train_internet.csv").head(1000)
df_all = pd.concat([train_df, internet_df], ignore_index=True)

# 标签列
label = 'isDefault'

# 编码分类变量
cat_cols = df_all.select_dtypes(include='object').columns.tolist()
for col in cat_cols:
    df_all[col] = LabelEncoder().fit_transform(df_all[col].astype(str))

# 删除无关列
df_all.drop(columns=['loan_id'], inplace=True, errors='ignore')

# 特征与标签分离
X = df_all.drop(columns=[label])
y = df_all[label]

# 划分训练集与验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 构建模型
log_model = LogisticRegression(max_iter=1000)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
lgb_model = lgb.LGBMClassifier(n_estimators=100, random_state=42)

# VotingClassifier 融合
voting_clf = VotingClassifier(
    estimators=[('lr', log_model), ('rf', rf_model), ('lgb', lgb_model)],
    voting='soft'
)
voting_clf.fit(X_train, y_train)

# 验证集预测与评估
voting_probs = voting_clf.predict_proba(X_val)[:, 1]
voting_auc = roc_auc_score(y_val, voting_probs)

# 绘图
fpr, tpr, _ = roc_curve(y_val, voting_probs)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'Voting Classifier (AUC = {voting_auc:.4f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='black', label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Voting Classifier')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("voting_classifier_roc.png")
plt.show()
