import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from preprocess import load_data, vectorize_text

# 数据文件路径（根据实际路径修改）
positive_path = "/Users/hanasimple/PycharmProjects/pythonProject/标题错误分类系统(信息检索)/data/positive_trainingSet"
negative_path = "/Users/hanasimple/PycharmProjects/pythonProject/标题错误分类系统(信息检索)/data/negative_trainingSet"
test_path = "/Users/hanasimple/PycharmProjects/pythonProject/标题错误分类系统(信息检索)/data/testSet-1000.xlsx"

print("开始执行 Naive Bayes 分类器...")

# 加载数据
train_data, test_data = load_data(positive_path, negative_path, test_path)

# 向量化文本数据
X_train, y_train, X_test, y_test = vectorize_text(train_data, test_data)

# 训练 Naive Bayes 分类器
print("开始训练模型...")
nb_model = MultinomialNB(alpha=1.0)  # 平滑参数 alpha 可调整
nb_model.fit(X_train, y_train)
print("训练模型完成！")

# 评估模型
print("开始评估模型...")
y_pred = nb_model.predict(X_test)

# 输出分类报告
print("分类报告：")
print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

# 计算并输出各项指标
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print(f"准确率: {accuracy:.2f}")
print(f"精确率: {precision:.2f}")
print(f"召回率: {recall:.2f}")
print(f"F1 分数: {f1:.2f}")
print("程序运行成功，无错误！")