import os
import numpy as np
from sklearn.decomposition import PCA

# 定义文件路径
base_path = "/Users/hanasimple/Desktop/学习/代码/分布式系统与大数据分析/大作业2/att_faces"

# 加载所有 .npy 文件数据
all_images = []
for i in range(1, 41):  # 遍历文件夹 s1 到 s40
    folder_path = os.path.join(base_path, f"s{i}")
    for file_name in os.listdir(folder_path):
        if file_name.endswith(".npy"):
            file_path = os.path.join(folder_path, file_name)
            image_data = np.load(file_path)  # 加载 .npy 文件
            all_images.append(image_data.flatten())  # 展平并添加到列表

# 转换为NumPy数组
all_images = np.array(all_images)

# 1. 计算累积方差贡献率以确定最佳维度数
pca_full = PCA().fit(all_images)
cumulative_variance_ratio = np.cumsum(pca_full.explained_variance_ratio_)

# 2. 找到解释95%方差的最小维度数
target_variance_ratio = 0.95
optimal_dimension = np.argmax(cumulative_variance_ratio >= target_variance_ratio) + 1
print(f"解释95%方差所需的最小维度数: {optimal_dimension}")

# 3. 提取前10个主成分作为新基向量
pca = PCA(n_components=10)
image_data_pca = pca.fit_transform(all_images)

# 输出前10个主成分（基向量）
print("前10个新空间的基向量:")
print(pca.components_)