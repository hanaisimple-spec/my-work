# 导入必要的库
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 加载数据集
file_path = '/Users/hanasimple/Desktop/学习/代码/分布式系统与大数据分析/airdelay_small.csv'
data = pd.read_csv(file_path)

# 数据清洗步骤
columns_to_drop = [
    'CancellationCode', 'LateAircraftDelay', 'SecurityDelay', 'NASDelay',
    'WeatherDelay', 'CarrierDelay'
]
cleaned_data = data.drop(columns=columns_to_drop)

# 为相关列填充缺失值
cleaned_data['AirTime'] = cleaned_data['AirTime'].fillna(cleaned_data['AirTime'].median())
cleaned_data['TaxiOut'] = cleaned_data['TaxiOut'].fillna(cleaned_data['TaxiOut'].median())
cleaned_data['TaxiIn'] = cleaned_data['TaxiIn'].fillna(cleaned_data['TaxiIn'].median())
cleaned_data['DepDelay'] = cleaned_data['DepDelay'].fillna(cleaned_data['DepDelay'].median())
cleaned_data['ArrDelay'] = cleaned_data['ArrDelay'].fillna(cleaned_data['ArrDelay'].median())

# 删除包含剩余缺失值的行
final_data = cleaned_data.dropna()

# 将回归目标变量转换为二元分类目标变量
final_data['Delayed'] = (final_data['ArrDelay'] > 15).astype(int)

# 定义特征和二分类目标
features = ['Month', 'DayofMonth', 'DayOfWeek', 'CRSDepTime', 'CRSArrTime',
            'FlightNum', 'CRSElapsedTime', 'Distance', 'TaxiIn', 'TaxiOut', 'DepDelay']
target = 'Delayed'

# 将数据拆分为训练集和测试集
X = final_data[features]
y = final_data[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 初始化并训练随机森林模型
random_forest_model = RandomForestClassifier(n_estimators=100, random_state=42)
random_forest_model.fit(X_train, y_train)

# 进行预测并评估模型
y_pred = random_forest_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

# 获取特征的重要性
feature_importances = random_forest_model.feature_importances_

# 将特征及其重要性存入数据框，按重要性降序排列
importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': feature_importances
}).sort_values(by='Importance', ascending=False)

# 输出重要性数据框
print("特征的重要性：")
print(importance_df)
# 输出结果
print("准确率:", accuracy)
print("分类报告:\n", classification_rep)
