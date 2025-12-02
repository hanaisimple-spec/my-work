import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# 设置 Seaborn 主题
sns.set(style="whitegrid")

# 加载预处理好的数据
train_processed = pd.read_csv("train_processed.csv")
train_data = train_processed.copy()
train_data = train_data[train_data["isDefault"].notnull()]

# 设置变量清单
selected_features = [
    "total_loan",          # 连续：贷款金额
    "debt_loan_ratio",     # 连续：负债率
    "work_year",           # 离散/数值：工作年限
    "credit_month_gap",    # 连续：信用记录时长
    "del_in_18month",      # 连续：近18个月违约次数
    "employer_type",       # 类别：雇主类型（已编码）
    "industry"             # 类别：行业（已编码）
]

# 创建子图画布
fig, axes = plt.subplots(4, 2, figsize=(20, 20))
axes = axes.flatten()

# 遍历变量绘图
for i, feature in enumerate(selected_features):
    ax = axes[i]
    try:
        if train_data[feature].nunique() <= 10 or train_data[feature].dtype == "object":
            # 类别变量用 barplot
            sns.barplot(x=feature, y="isDefault", data=train_data, ax=ax)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=30)
        else:
            # 连续变量用 KDE 图
            data = train_data[[feature, "isDefault"]].copy()
            data = data[pd.to_numeric(data[feature], errors='coerce').notnull()]
            data[feature] = data[feature].astype(float)
            sns.kdeplot(data=data, x=feature, hue="isDefault", common_norm=False,
                        fill=True, alpha=0.5, ax=ax)
        ax.set_title(f"{feature} vs isDefault", fontsize=13)
    except Exception as e:
        ax.text(0.5, 0.5, f"Error: {feature}\n{str(e)}", ha='center', va='center')
        ax.set_title(f"{feature} - Error", fontsize=12)

# 删除空白子图（若有）
for j in range(len(selected_features), len(axes)):
    fig.delaxes(axes[j])

# 调整子图间距，保存为 PDF 文件
fig.subplots_adjust(hspace=0.4, wspace=0.3)
plt.savefig("variable_vs_isDefault.pdf", format="pdf")
plt.close()

print("✅ 图像已成功绘制并保存为 PDF 文件：variable_vs_isDefault.pdf")
