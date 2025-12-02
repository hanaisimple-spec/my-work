import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def visualize_tsne(X, y, title="t-SNE Visualization"):
    """
    使用 t-SNE 降维并绘制二维散点图。

    Args:
        X (array-like): 特征矩阵。
        y (array-like): 标签数组。
        title (str): 图表标题。
    """
    tsne = TSNE(n_components=2, random_state=42)
    X_embedded = tsne.fit_transform(X)

    plt.figure(figsize=(10, 7))
    plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=y, cmap="viridis", s=5)
    plt.colorbar()
    plt.title(title)
    plt.show()