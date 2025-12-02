from preprocess import load_data, vectorize_text

# 数据路径
positive_path = "/Users/hanasimple/PycharmProjects/pythonProject/标题错误分类系统(信息检索)/data/positive_trainingSet"
negative_path = "/Users/hanasimple/PycharmProjects/pythonProject/标题错误分类系统(信息检索)/data/negative_trainingSet"
test_path = "/Users/hanasimple/PycharmProjects/pythonProject/标题错误分类系统(信息检索)/data/testSet-1000.xlsx"

# 加载数据
train_data, test_data = load_data(positive_path, negative_path, test_path)

# 向量化数据
X_train, y_train, X_test, y_test = vectorize_text(train_data, test_data)

# 检查向量化结果
print(f"训练特征矩阵维度: {X_train.shape}")
print(f"测试特征矩阵维度: {X_test.shape}")
print(f"训练标签维度: {y_train.shape}")
print(f"测试标签维度: {y_test.shape}")