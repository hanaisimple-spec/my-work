#数据清洗
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# 1. 读取数据文件
# 注意：路径需要根据你的实际路径修改
train_public = pd.read_csv("/Users/hanasimple/Desktop/学习/机器学习/train_public.csv")
train_internet = pd.read_csv("/Users/hanasimple/Desktop/学习/机器学习/train_internet.csv", nrows=1000)  # 节省内存，仅用前1000行
test_public = pd.read_csv("/Users/hanasimple/Desktop/学习/机器学习/test_public.csv")

# 2. 添加来源标签，便于区分数据来源
train_public["source"] = "public"
train_internet["source"] = "internet"
test_public["source"] = "test"
test_public["isDefault"] = np.nan  # 补上标签列，方便合并

# 3. 合并三个数据集，便于统一处理
df_all = pd.concat([train_public, train_internet, test_public], ignore_index=True)

# 4. work_year 字段处理：文本转换为数值
def convert_work_year(x):
    if pd.isnull(x):
        return -1
    x = str(x)
    if '<' in x:
        return 0
    elif '10+' in x:
        return 10
    else:
        return int(x.strip().replace(' years', '').replace(' year', ''))

df_all['work_year'] = df_all['work_year'].apply(convert_work_year)

# 5. 时间字段转换为标准 datetime 类型
for col in ['earlies_credit_mon', 'issue_date']:
    df_all[col] = pd.to_datetime(df_all[col], errors='coerce')

# 6. 构造衍生变量：信用记录时长（单位：月）
df_all['credit_month_gap'] = (df_all['issue_date'] - df_all['earlies_credit_mon']).dt.days // 30

# 7. 缺失值填充
# 数值型字段 → 用中位数填充
num_cols = df_all.select_dtypes(include=[np.number]).columns.tolist()
for col in num_cols:
    df_all[col] = df_all[col].fillna(df_all[col].median())

# 类别型字段 → 用"missing"字符串填充
cat_cols = df_all.select_dtypes(include=['object']).columns.tolist()
for col in cat_cols:
    df_all[col] = df_all[col].fillna("missing")

# 8. 类别变量编码：将类别变量转为整数编号
label_cols = ['employer_type', 'industry']
for col in label_cols:
    le = LabelEncoder()
    df_all[col] = le.fit_transform(df_all[col].astype(str))

# 9. 拆分训练集和测试集
train_processed = df_all[df_all['source'].isin(['public', 'internet'])].copy()
test_processed = df_all[df_all['source'] == 'test'].copy()

# 10. 可选：保存处理后的数据为 CSV 文件（提交或建模使用）
#train_processed.to_csv("train_processed.csv", index=False)
#test_processed.to_csv("test_processed.csv", index=False)

print("✅ 数据预处理完成！")
print("训练集 shape：", train_processed.shape)
print("测试集 shape：", test_processed.shape)

