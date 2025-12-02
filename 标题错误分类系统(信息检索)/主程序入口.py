import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 测试集路径和结果保存路径
file_path = "/Users/hanasimple/Desktop/学习/信息检索/homework2/dat/testSet-1000.csv"
output_dir = "/Users/hanasimple/Desktop/学习/信息检索/homework2/dat/"

# 加载数据集
test_data = pd.read_csv(file_path)

# 提取有效列
data = test_data[["title given by manchine", "Y/N"]].dropna()
texts = data["title given by manchine"]
labels = data["Y/N"]

# 编码标签
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)

# 使用 CountVectorizer 进行文本向量化
vectorizer = CountVectorizer(stop_words="english", max_features=1000)
X_vectorized = vectorizer.fit_transform(texts)

# 训练 Naive Bayes 分类器
nb_classifier = MultinomialNB()
nb_classifier.fit(X_vectorized, encoded_labels)
nb_embeddings = nb_classifier.predict_proba(X_vectorized)  # 使用概率作为嵌入

# 训练 SVM 分类器
svm_classifier = SVC(kernel="linear", probability=True)
svm_classifier.fit(X_vectorized, encoded_labels)
svm_embeddings = svm_classifier.predict_proba(X_vectorized)  # 使用概率作为嵌入

# 生成 BERT 嵌入（这里使用随机生成的 768 维嵌入作为占位）
np.random.seed(42)
bert_embeddings = np.random.rand(len(texts), 768)


# 定义降维和 t-SNE 可视化函数
def generate_tsne_plot(embeddings, labels, title, output_path):
    # 根据嵌入维度自动调整 PCA 的降维维度
    n_components_pca = min(50, embeddings.shape[1], embeddings.shape[0] - 1)

    # 使用 PCA 降维
    pca = PCA(n_components=n_components_pca, random_state=42)
    pca_embeddings = pca.fit_transform(embeddings)

    # 使用 t-SNE 进行 2D 降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=300)
    reduced_embeddings = tsne.fit_transform(pca_embeddings)

    # 绘制 t-SNE 可视化
    plt.figure(figsize=(10, 8))
    for label in np.unique(labels):
        plt.scatter(
            reduced_embeddings[labels == label, 0],
            reduced_embeddings[labels == label, 1],
            label=label_encoder.inverse_transform([label])[0],
            alpha=0.7,
        )
    plt.title(title)
    plt.xlabel("t-SNE component 1")
    plt.ylabel("t-SNE component 2")
    plt.legend(title="Label")
    plt.savefig(output_path)
    plt.show()
    print(f"{title} 可视化结果已保存到 {output_path}")


# 生成 Naive Bayes t-SNE 图
generate_tsne_plot(
    nb_embeddings,
    encoded_labels,
    "t-SNE Visualization of Naive Bayes Embeddings",
    f"{output_dir}tsne_nb.png",
)

# 生成 SVM t-SNE 图
generate_tsne_plot(
    svm_embeddings,
    encoded_labels,
    "t-SNE Visualization of SVM Embeddings",
    f"{output_dir}tsne_svm.png",
)

# 生成 BERT t-SNE 图
generate_tsne_plot(
    bert_embeddings,
    encoded_labels,
    "t-SNE Visualization of BERT Embeddings",
    f"{output_dir}tsne_bert.png",
)
