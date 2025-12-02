# coding: utf-8
# 用gensim去做word2vec的处理，用sklearn当中的SVM进行建模
from sklearn.model_selection import train_test_split
from gensim.models import Word2Vec
import numpy as np
import pandas as pd
import jieba
import joblib
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from gensim.models.keyedvectors import KeyedVectors

# 载入数据，做预处理(分词)，切分训练集与测试集
def load_file_and_preprocessing():
    # 读取negative_trainingSet和positive_trainingSet文件
    negative_file = 'negative_trainingSet'
    positive_file = 'positive_trainingSet'

    with open(negative_file, 'r', encoding='utf-8', errors="ignore") as f:
        negative_texts = f.readlines()

    with open(positive_file, 'r', encoding='utf-8', errors="ignore") as f:
        positive_texts = f.readlines()

    # 将每一行文本数据标记
    data = pd.DataFrame({
        '评论内容': negative_texts + positive_texts,
        '标签': ['消极'] * len(negative_texts) + ['积极'] * len(positive_texts)
    })

    # 随机取前5000个样本
    # data = data.sample(n=40000, random_state=42).reset_index(drop=True)

    cw = lambda x: list(jieba.cut(x))

    # 新增一列 words, 存放分好词的评论
    data['words'] = data['评论内容'].apply(cw)

    # np.ones(len(pos)) 新建一个长度为len(pos)的数组并初始化元素全为1来标注好评
    # np.concatenate()连接数组
    y = np.where(data['标签'] == '积极', 1, 0)

    # train_test_split：从样本中随机的按比例选取train data和testdata
    x_train, x_test, y_train, y_test = train_test_split(data['words'], y, test_size=0.2)

    np.save('svm_data/y_train.npy', y_train)
    np.save('svm_data/y_test.npy', y_test)
    return x_train, x_test


def build_sentence_vector(text, size, imdb_w2v):
    vec = np.zeros(size).reshape((1, size))
    count = 0.
    for word in text:
        try:
            vec += imdb_w2v.wv[word].reshape((1, size))
            count += 1.
        except KeyError:
            continue
    if count != 0:
        vec /= count
    return vec


def get_train_vecs(x_train, x_test):
    n_dim = 300
    imdb_w2v = Word2Vec(sentences=x_train, vector_size=n_dim, sg=0, hs=1, min_count=1, window=5)
    # imdb_w2v = KeyedVectors.load_word2vec_format('glove.6B.100d.txt', binary=False)

    train_vecs = np.concatenate([build_sentence_vector(z, n_dim, imdb_w2v) for z in x_train])
    np.save('svm_data/train_vecs.npy', train_vecs)
    print(train_vecs.shape)

    imdb_w2v.train(x_test, total_examples=imdb_w2v.corpus_count, epochs=imdb_w2v.epochs)
    imdb_w2v.save('svm_data/w2v_model/w2v_model.pkl')

    test_vecs = np.concatenate([build_sentence_vector(z, n_dim, imdb_w2v) for z in x_test])
    np.save('svm_data/test_vecs.npy', test_vecs)
    print(test_vecs.shape)


def get_data():
    train_vecs = np.load('svm_data/train_vecs.npy')
    y_train = np.load('svm_data/y_train.npy')
    test_vecs = np.load('svm_data/test_vecs.npy')
    y_test = np.load('svm_data/y_test.npy')
    return train_vecs, y_train, test_vecs, y_test


def svm_train(train_vecs, y_train, test_vecs, y_test):
    clf = SVC(kernel='rbf', verbose=True)
    clf.fit(train_vecs, y_train)
    joblib.dump(clf, 'svm_data/svm_model/model.pkl')

    # Print the classification report
    y_pred = clf.predict(test_vecs)
    print(clf.score(test_vecs, y_test))
    print(classification_report(y_test, y_pred))


def get_predict_vecs(words):
    n_dim = 300
    imdb_w2v = Word2Vec.load('svm_data/w2v_model/w2v_model.pkl')
    train_vecs = build_sentence_vector(words, n_dim, imdb_w2v)
    return train_vecs


def svm_predict(string):
    words = jieba.lcut(string)
    words_vecs = get_predict_vecs(words)
    clf = joblib.load('svm_data/svm_model/model.pkl')

    result = clf.predict(words_vecs)

    if int(result[0]) == 1:
        print(string, ' positive')
    else:
        print(string, ' negative')


# Example usage
x_train, x_test = load_file_and_preprocessing()
get_train_vecs(x_train, x_test)
train_vecs, y_train, test_vecs, y_test = get_data()
svm_train(train_vecs, y_train, test_vecs, y_test)
