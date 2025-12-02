import numpy as np
from gensim.models import Word2Vec
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt

# 设置显示中文字体（防止乱码）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 角色列表（主角名单）
roles = ["方鸿渐", "唐晓芙", "苏文纨", "鲍小姐", "孙太太"]

# 读取分词结果
segmented_file = "/Users/hanasimple/Desktop/学习/代码/统计建模/围城大作业/围城_split.txt"

with open(segmented_file, "r", encoding="utf-8") as f:
    sentences = [line.strip().split() for line in f.readlines()]

# 训练 Word2Vec 模型
print("开始训练词向量模型...")
model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4)
print("词向量模型训练完成！")

# 确保角色名称存在于词向量模型中
valid_roles = [role for role in roles if role in model.wv]
role_vectors = np.array([model.wv[role] for role in valid_roles])

print(f"有效角色: {valid_roles}")

# 计算余弦距离矩阵
from scipy.spatial.distance import cosine
cosine_distances = pdist(role_vectors, metric="cosine")
distance_matrix = squareform(cosine_distances)

# 输出亲密度矩阵
print("亲密度矩阵（余弦距离）:")
print(distance_matrix)

# 层次聚类分析
linkage_matrix = linkage(cosine_distances, method="average")

# 绘制层次聚类图
plt.figure(figsize=(10, 7))
dendrogram(linkage_matrix, labels=valid_roles, leaf_rotation=45)
plt.title("围城主要角色亲密度层次聚类")
plt.xlabel("角色名称")
plt.ylabel("余弦距离")
plt.show()