from sklearn.svm import SVC
from sklearn.metrics import classification_report

# 训练 SVM 分类器
def train_svm_classifier(X_train, y_train):
    """
    训练 SVM 分类器。

    Args:
        X_train (sparse matrix): 训练特征矩阵。
        y_train (array-like): 训练标签。

    Returns:
        model: 训练好的 SVM 模型。
    """
    model = SVC(kernel="linear", probability=True)
    model.fit(X_train, y_train)
    return model

# 评估 SVM 分类器
def evaluate_svm_classifier(model, X_test, y_test):
    """
    评估 SVM 模型的性能。

    Args:
        model: 训练好的 SVM 模型。
        X_test (sparse matrix): 测试特征矩阵。
        y_test (array-like): 测试标签。
    """
    y_pred = model.predict(X_test)  # 预测标签
    print("SVM Classification Report:")
    print(classification_report(y_test, y_pred))