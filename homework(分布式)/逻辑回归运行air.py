# 导入必要的库
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

#加载数据
file_path = '/Users/hanasimple/Desktop/学习/代码/分布式系统与大数据分析/airdelay_small.csv'
data = pd.read_csv(file_path)

# 清洗数据
columns_to_drop = [
    'CancellationCode', 'LateAircraftDelay', 'SecurityDelay', 'NASDelay',
    'WeatherDelay', 'CarrierDelay'
]
cleaned_data = data.drop(columns=columns_to_drop)

# 为相关列填充缺失值
cleaned_data['AirTime'].fillna(cleaned_data['AirTime'].median(), inplace=True)
cleaned_data['TaxiOut'].fillna(cleaned_data['TaxiOut'].median(), inplace=True)
cleaned_data['TaxiIn'].fillna(cleaned_data['TaxiIn'].median(), inplace=True)
cleaned_data['DepDelay'].fillna(cleaned_data['DepDelay'].median(), inplace=True)
cleaned_data['ArrDelay'].fillna(cleaned_data['ArrDelay'].median(), inplace=True)

# 删除包含剩余缺失值的行
final_data = cleaned_data.dropna()

# 将回归目标变量转换为二元分类目标变量
# 如果 ArrDelay > 15（被视为延误），则为1，否则为0
final_data['Delayed'] = (final_data['ArrDelay'] > 15).astype(int)

# 定义特征和二分类目标
features = ['Month', 'DayofMonth', 'DayOfWeek', 'CRSDepTime', 'CRSArrTime',
            'FlightNum', 'CRSElapsedTime', 'Distance', 'TaxiIn', 'TaxiOut', 'DepDelay']
target = 'Delayed'

# 将数据拆分为训练集和测试集
X = final_data[features]
y = final_data[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 初始化并训练逻辑回归模型
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train, y_train)

# 进行预测并评估模型
y_pred = logistic_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

# 获取特征的系数
coefficients = logistic_model.coef_[0]

# 将特征及其系数存入数据框，按系数大小（非绝对值）降序排列
importance_df = pd.DataFrame({
    'Feature': features,
    'Coefficient': coefficients
}).sort_values(by='Coefficient', ascending=False)

# 输出特征的影响力数据框
print("特征的影响力（按原始系数大小排序）：")
print(importance_df)
# 输出结果
print("Accuracy:", accuracy)
print("Classification Report:\n", classification_rep)