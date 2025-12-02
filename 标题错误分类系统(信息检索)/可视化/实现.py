
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 1. 加载数据
file_path = '/Users/hanasimple/Desktop/学习/信息检索/homework2/dat/SVM-predictions.csv'
data = pd.read_csv(file_path)

# 2. 处理缺失值
data['original title'] = data['original title'].fillna('')

# 3. 文本向量化
vectorizer = TfidfVectorizer(max_features=300)  # 限制特征数量为300，用于降维
title_vectors = vectorizer.fit_transform(data['original title'])

# 4. PCA 降维到二维
pca = PCA(n_components=2)
reduced_vectors = pca.fit_transform(title_vectors.toarray())

# 5. 添加 PCA 结果到数据
data['pca_x'] = reduced_vectors[:, 0]
data['pca_y'] = reduced_vectors[:, 1]

# 6. 定义颜色映射
color_map = {'Y': 'green', 'N': 'red'}
data['color'] = data['Y/N'].map(color_map)
data['predicted_color'] = data['predicted'].map(color_map)

# 7. 检查真实标签分布
true_label_distribution = data['Y/N'].value_counts()
print("真实标签分布：")
print(true_label_distribution)

# 8. 检查预测标签分布
predicted_label_distribution = data['predicted'].value_counts()
print("预测标签分布：")
print(predicted_label_distribution)

# 9. 增强可视化：真实标签分布
point_size = 50  # 点的大小

plt.figure(figsize=(12, 8))
plt.scatter(data['pca_x'], data['pca_y'], c=data['color'], s=point_size, alpha=0.7)
plt.title("2D PCA Visualization of Title Vectors (True Labels Y/N)")
plt.xlabel("PCA Dimension 1")
plt.ylabel("PCA Dimension 2")

# 添加标签说明（真实标签）
for label, count, color in zip(true_label_distribution.index, true_label_distribution.values, ['green', 'red']):
    plt.text(
        0.05, 0.95 - 0.1 * true_label_distribution.index.tolist().index(label),  # 根据位置调整
        f"Label '{label}': {count} samples", color=color, fontsize=12,
        transform=plt.gca().transAxes
    )

plt.show()

# 10. 增强可视化：预测标签分布
plt.figure(figsize=(12, 8))
plt.scatter(data['pca_x'], data['pca_y'], c=data['predicted_color'], s=point_size, alpha=0.7)
plt.title("2D PCA Visualization of Title Vectors (Predicted Labels)")
plt.xlabel("PCA Dimension 1")
plt.ylabel("PCA Dimension 2")

# 添加标签说明（预测标签）
for label, count, color in zip(predicted_label_distribution.index, predicted_label_distribution.values, ['green', 'red']):
    plt.text(
        0.05, 0.95 - 0.1 * predicted_label_distribution.index.tolist().index(label),  # 根据位置调整
        f"Predicted '{label}': {count} samples", color=color, fontsize=12,
        transform=plt.gca().transAxes
    )

plt.show()