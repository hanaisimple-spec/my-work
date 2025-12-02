from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# 计算分类器指标
def calculate_metrics(y_true, y_pred):
    """
    计算常用分类指标。

    Args:
        y_true (list or array): 真实标签。
        y_pred (list or array): 预测标签。

    Returns:
        dict: 各类指标的字典。
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision (macro)": precision_score(y_true, y_pred, average="macro"),
        "recall (macro)": recall_score(y_true, y_pred, average="macro"),
        "f1 (macro)": f1_score(y_true, y_pred, average="macro"),
        "precision (micro)": precision_score(y_true, y_pred, average="micro"),
        "recall (micro)": recall_score(y_true, y_pred, average="micro"),
        "f1 (micro)": f1_score(y_true, y_pred, average="micro"),
    }
    return metrics

# 打印分类报告
def print_classification_report(y_true, y_pred):
    """
    打印分类报告，包括 Precision、Recall 和 F1。

    Args:
        y_true (list or array): 真实标签。
        y_pred (list or array): 预测标签。
    """
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))