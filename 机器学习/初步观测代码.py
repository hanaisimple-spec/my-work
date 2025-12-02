##########################################################
#一大，可视化部分代码
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取并预处理
df = pd.read_csv("/Users/hanasimple/Desktop/学习/机器学习/train_public.csv")

# 提取核心变量并转换为数值
cols = ["total_loan", "interest", "monthly_payment", "isDefault"]
df = df[cols].apply(pd.to_numeric, errors="coerce")
df = df.dropna()
df["isDefault"] = df["isDefault"].astype(int)

# 设置风格
sns.set(style="whitegrid")

# 贷款金额 KDE
plt.figure(figsize=(10, 6))
sns.kdeplot(data=df, x="total_loan", hue="isDefault")
plt.title("Loan Amount Distribution by Default Status")
plt.xlabel("Total Loan Amount")
plt.ylabel("Density")
plt.legend(title="isDefault", labels=["No Default", "Default"])
plt.tight_layout()
plt.savefig("loan_vs_default.png")
plt.show()

# 利率 KDE
plt.figure(figsize=(10, 6))
sns.kdeplot(data=df, x="interest", hue="isDefault")
plt.title("Interest Rate Distribution by Default Status")
plt.xlabel("Interest Rate")
plt.ylabel("Density")
plt.legend(title="isDefault", labels=["No Default", "Default"])
plt.tight_layout()
plt.savefig("interest_vs_default.png")
plt.show()

# 月供 KDE
plt.figure(figsize=(10, 6))
sns.kdeplot(data=df, x="monthly_payment", hue="isDefault")
plt.title("Monthly Payment Distribution by Default Status")
plt.xlabel("Monthly Payment")
plt.ylabel("Density")
plt.legend(title="isDefault", labels=["No Default", "Default"])
plt.tight_layout()
plt.savefig("payment_vs_default.png")
plt.show()
