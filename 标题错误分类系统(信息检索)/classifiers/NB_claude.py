import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from nltk.corpus import stopwords
import seaborn as sns
import nltk

# NLTK下载
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)


def read_file(file_path):
    # 直接读取nt.txt和pt.txt文件，假设它们已经进行了预处理
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
        lines = file.readlines()  # 读取所有行
    return lines

def read_and_prepare_data():
    # 读取数据
    nt_lines = read_file('D:/IR/project2/process_nt.txt')
    pt_lines = read_file('D:/IR/project2/process_pt.txt')

    # 创建标签
    nt_labels = [0] * len(nt_lines)
    pt_labels = [1] * len(pt_lines)

    # 合并数据
    all_train_text = nt_lines + pt_lines
    all_train_labels = nt_labels + pt_labels

    # 读取测试数据
    test_data = pd.read_csv('D:/IR/project2/preprocessed_testSet.csv')
    X_test_data = test_data['processed_title'].astype(str)
    y_test_labels = test_data['Y/N'].apply(lambda x: 1 if x == 'Y' else 0)

    return all_train_text, all_train_labels, X_test_data, y_test_labels


def visualize_decision_boundary(X_embedded, y_true, y_pred, title):
    plt.figure(figsize=(10, 8))

    # 创建网格
    x_min, x_max = X_embedded[:, 0].min() - 1, X_embedded[:, 0].max() + 1
    y_min, y_max = X_embedded[:, 1].min() - 1, X_embedded[:, 1].max() + 1

    # 绘制散点图
    scatter = plt.scatter(X_embedded[:, 0], X_embedded[:, 1],
                          c=y_true, cmap='RdYlBu',
                          marker='o', s=50, alpha=0.6)

    # 绘制预测错误的点
    errors = y_true != y_pred
    if np.any(errors):
        plt.scatter(X_embedded[errors, 0], X_embedded[errors, 1],
                    c='white', marker='o', s=100, label='错误预测',
                    alpha=0.6, edgecolors='black')

    plt.title(title)
    plt.colorbar(scatter)
    plt.legend()
    plt.tight_layout()


def plot_performance_metrics(y_true, y_pred, y_prob):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1)
    ax1.set_title('混淆矩阵')
    ax1.set_xlabel('预测标签')
    ax1.set_ylabel('真实标签')

    # Precision-Recall曲线
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ax2.plot(recall, precision, label='Precision-Recall curve')
    ax2.fill_between(recall, precision, alpha=0.2)
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall 曲线')
    ax2.grid(True)

    plt.tight_layout()
    plt.show()


def main():
    # 准备数据
    X_train_text, y_train, X_test_text, y_test = read_and_prepare_data()

    # 特征提取
    vectorizer = CountVectorizer(stop_words=stopwords.words('english'))
    X_train_vec = vectorizer.fit_transform(X_train_text)
    X_test_vec = vectorizer.transform(X_test_text)

    # 降维
    svd = TruncatedSVD(n_components=50, random_state=42)
    X_train_svd = svd.fit_transform(X_train_vec)
    X_test_svd = svd.transform(X_test_vec)

    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_train_tsne = tsne.fit_transform(X_train_svd)
    X_test_tsne = tsne.fit_transform(X_test_svd)

    # 训练模型
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # 预测
    y_train_pred = model.predict(X_train_vec)
    y_test_pred = model.predict(X_test_vec)
    y_test_prob = model.predict_proba(X_test_vec)[:, 1]

    # 可视化决策边界
    visualize_decision_boundary(X_train_tsne, y_train, y_train_pred,
                                '训练集分类结果可视化')
    visualize_decision_boundary(X_test_tsne, y_test, y_test_pred,
                                '测试集分类结果可视化')

    # 打印分类报告
    print("\n测试集分类报告:")
    print(classification_report(y_test, y_test_pred))

    # 可视化性能指标
    plot_performance_metrics(y_test, y_test_pred, y_test_prob)


if __name__ == "__main__":
    main()