import pandas as pd
import jieba
import joblib
import numpy as np
from gensim.models import Word2Vec
from sklearn.metrics import classification_report, accuracy_score

# 载入预训练模型
svm_model = joblib.load('svm_data/svm_model/model.pkl')
w2v_model = Word2Vec.load('svm_data/w2v_model/w2v_model.pkl')


def build_sentence_vector(text, size, w2v_model):
    vec = np.zeros(size).reshape((1, size))
    count = 0.
    for word in text:
        try:
            vec += w2v_model.wv[word].reshape((1, size))
            count += 1.
        except KeyError:
            continue
    if count != 0:
        vec /= count
    return vec


def predict_sentiment(title):
    words = jieba.lcut(title)
    words_vecs = build_sentence_vector(words, 300, w2v_model)
    result = svm_model.predict(words_vecs)
    return 'Y' if int(result[0]) == 1 else 'N'


# 清理无效字符的函数
def clean_text(text):
    if isinstance(text, str):
        return ''.join(e for e in text if e.isalnum() or e.isspace())
    return text


# 读取Excel文件并进行数据清理
def read_clean_excel(file_path, sheet_name):
    df = pd.read_excel(file_path, sheet_name=sheet_name, engine='openpyxl', dtype=str)  # 读取为字符串类型
    # 去除空白行
    df.dropna(subset=['title given by manchine', 'Y/N'], inplace=True)

    # 清理无效字符
    df['title given by manchine'] = df['title given by manchine'].apply(clean_text)
    df['Y/N'] = df['Y/N'].apply(clean_text)

    return df


# 读取和清理数据
df = read_clean_excel('testSet-1000.xlsx', 'Sheet1')

# 进行情感预测
df['predicted'] = df['title given by manchine'].apply(predict_sentiment)

# 将'Y/N'列转换为统一格式
df['Y/N'] = df['Y/N'].apply(lambda x: x.strip())

# 输出分类报告和准确率
print(classification_report(df['Y/N'], df['predicted']))
accuracy = accuracy_score(df['Y/N'], df['predicted'])
print(f"Accuracy: {accuracy:.2f}")

# 将结果保存到新的Excel文件
df.to_excel('testSet-1000_with_predictions.xlsx', index=False)
