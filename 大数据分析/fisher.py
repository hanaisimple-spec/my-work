import os
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import accuracy_score

# 定义主路径
base_path = "/Users/hanasimple/Desktop/学习/代码/分布式系统与大数据分析/大作业2/att_faces"

# 加载所有 .npy 文件数据
train_data, train_labels = [], []
test_data, test_labels = [], []

folders = [f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))]

for folder in folders:
    folder_path = os.path.join(base_path, folder)
    files = [f for f in os.listdir(folder_path) if f.endswith('.npy')]

    # 按文件名排序以确保一致性
    files.sort()
    data = [np.load(os.path.join(folder_path, f)) for f in files]

    # 分割训练集和测试集（前9个为训练集，最后一个为测试集）
    train_data.extend(data[:-1])  # 前9个文件
    train_labels.extend([folder] * (len(data) - 1))
    test_data.append(data[-1])  # 最后一个文件
    test_labels.append(folder)

# 转换为 NumPy 数组
train_data = np.array(train_data)
train_labels = np.array(train_labels)
test_data = np.array(test_data)
test_labels = np.array(test_labels)

# 数据展平
train_data_flat = train_data.reshape(train_data.shape[0], -1)
test_data_flat = test_data.reshape(test_data.shape[0], -1)

# 使用 Fisher 判别分析 (LDA)
lda = LDA()
lda.fit(train_data_flat, train_labels)

# 预测测试集标签
predicted_labels = lda.predict(test_data_flat)

# 计算准确率
accuracy = accuracy_score(test_labels, predicted_labels)

# 输出结果
print(f"测试集准确率: {accuracy * 100:.2f}%")