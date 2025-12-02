import pandas as pd
from charset_normalizer import detect
from sklearn.feature_extraction.text import TfidfVectorizer

def detect_encoding(file_path):
    """
    自动检测文件编码。
    """
    with open(file_path, "rb") as f:
        result = detect(f.read())
    return result["encoding"]

def load_data(positive_path, negative_path, test_path):
    """
    加载训练数据和测试数据。
    """
    print("加载数据中...")

    # 检测文件编码
    positive_encoding = detect_encoding(positive_path)
    negative_encoding = detect_encoding(negative_path)

    # 加载正样本
    with open(positive_path, "r", encoding=positive_encoding) as f:
        positive_lines = f.readlines()
    positive_titles = pd.DataFrame({"title": [line.strip() for line in positive_lines]})
    positive_titles["label"] = 1

    # 加载负样本
    with open(negative_path, "r", encoding=negative_encoding) as f:
        negative_lines = f.readlines()
    negative_titles = pd.DataFrame({"title": [line.strip() for line in negative_lines]})
    negative_titles["label"] = 0

    # 合并训练数据
    train_data = pd.concat([positive_titles, negative_titles]).reset_index(drop=True)
    print(f"训练数据共 {len(train_data)} 条样本。")

    # 加载测试数据
    test_data = pd.read_excel(test_path)
    test_data["label"] = test_data["Y/N"].map({"Y": 1, "N": 0}).fillna(0).astype(int)
    print(f"测试数据共 {len(test_data)} 条样本。")

    return train_data, test_data

def preprocess_text(text):
    """
    文本预处理，统一格式。
    """
    return text.lower().strip()

def vectorize_text(train_data, test_data, max_features=20000):
    """
    将文本数据转换为 TF-IDF 特征矩阵。
    """
    print("向量化文本数据中...")

    # 文本预处理
    train_data["title"] = train_data["title"].apply(preprocess_text)
    test_data["original title"] = test_data["original title"].fillna("").apply(preprocess_text)

    # TF-IDF 向量化
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english", ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_data["title"])
    y_train = train_data["label"]

    X_test = vectorizer.transform(test_data["original title"])
    y_test = test_data["label"]

    print(f"训练特征矩阵维度: {X_train.shape}")
    print(f"测试特征矩阵维度: {X_test.shape}")

    return X_train, y_train, X_test, y_test