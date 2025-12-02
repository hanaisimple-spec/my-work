import os
import numpy as np
import pandas as pd
import seaborn as sns
from datetime import datetime
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import multiprocessing
import re
import pickle
from tqdm import tqdm  # 添加进度条
import time

# NLTK下载
print("Downloading NLTK data...")
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

# 设置工作目录和文件路径
BASE_DIR = "D:/IR/project2"
RESULT_DIR = os.path.join(BASE_DIR, "results")

if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)


def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(token) for token in tokens
              if token not in stop_words and len(token) > 2]
    return tokens


def read_file(file_path):
    try:
        print(f"\nReading file: {file_path}")
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            lines = file.readlines()

        processed_lines = []
        for line in tqdm(lines, desc="Processing lines"):
            if line.strip():
                processed_lines.append(preprocess_text(line.strip()))
        return processed_lines
    except Exception as e:
        print(f"Error reading file {file_path}: {str(e)}")
        return []


def get_document_vector(doc, w2v_model, vector_size=300):
    doc_vector = np.zeros(vector_size)
    valid_words = 0
    word_freq = {}
    for word in doc:
        if word in w2v_model.wv:
            word_freq[word] = word_freq.get(word, 0) + 1
    max_freq = max(word_freq.values()) if word_freq else 1
    for word, freq in word_freq.items():
        weight = (0.5 + 0.5 * freq / max_freq)
        doc_vector += w2v_model.wv[word] * weight
        valid_words += 1
    return doc_vector / valid_words if valid_words > 0 else doc_vector


def prepare_data():
    print("\n=== Data Preparation ===")
    start_time = time.time()

    print("Loading training data...")
    nt_tokens = read_file(os.path.join(BASE_DIR, 'process_nt.txt'))
    pt_tokens = read_file(os.path.join(BASE_DIR, 'process_pt.txt'))

    nt_labels = [0] * len(nt_tokens)
    pt_labels = [1] * len(pt_tokens)

    all_tokens = nt_tokens + pt_tokens
    all_labels = nt_labels + pt_labels

    print("\nLoading test data...")
    test_data = pd.read_csv(os.path.join(BASE_DIR, 'preprocessed_testSet.csv'))

    print("Processing test titles...")
    test_tokens = []
    for text in tqdm(test_data['processed_title'].astype(str), desc="Processing test data"):
        test_tokens.append(preprocess_text(text))

    test_labels = test_data['Y/N'].apply(lambda x: 1 if x == 'Y' else 0)

    elapsed_time = time.time() - start_time
    print(f"\nData preparation completed in {elapsed_time:.2f} seconds")

    return all_tokens, all_labels, test_tokens, test_labels


def train_word2vec(tokens):
    print("\n=== Training Word2Vec Model ===")
    start_time = time.time()

    cores = multiprocessing.cpu_count()
    print(f"Using {cores} CPU cores")

    model = Word2Vec(
        tokens,
        vector_size=300,
        window=10,
        min_count=2,
        workers=cores,
        sg=1,
        epochs=20,
        alpha=0.025,
        min_alpha=0.0001
    )

    elapsed_time = time.time() - start_time
    print(f"Word2Vec training completed in {elapsed_time:.2f} seconds")
    return model


def optimize_xgboost_parameters(X_train, y_train):
    print("\n=== Optimizing XGBoost Parameters ===")
    start_time = time.time()

    param_grid = {
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1],
        'n_estimators': [100, 200],
        'min_child_weight': [1, 3],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }

    model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42
    )

    grid_search = GridSearchCV(
        model,
        param_grid,
        cv=5,
        n_jobs=-1,
        verbose=2,  # 增加详细程度
        scoring='f1'
    )

    print("Starting grid search...")
    grid_search.fit(X_train, y_train)

    print("\nBest parameters found:")
    for param, value in grid_search.best_params_.items():
        print(f"{param}: {value}")

    elapsed_time = time.time() - start_time
    print(f"\nParameter optimization completed in {elapsed_time:.2f} seconds")
    return grid_search.best_estimator_


def save_results(y_test, y_pred, y_prob, X_train_scaled, y_train, X_test_scaled, feature_importance=None):
    print("\n=== Saving Results ===")
    start_time = time.time()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = os.path.join(RESULT_DIR, f'results_{timestamp}')
    os.makedirs(result_dir, exist_ok=True)

    print("Saving classification report...")
    with open(os.path.join(result_dir, 'classification_report.txt'), 'w') as f:
        f.write("Classification Report:\n")
        f.write("=" * 50 + "\n")
        f.write(classification_report(y_test, y_pred))
        f.write("\nConfusion Matrix:\n")
        f.write("=" * 50 + "\n")
        cm = confusion_matrix(y_test, y_pred)
        f.write(str(cm))
        accuracy = np.mean(y_test == y_pred)
        f.write(f"\n\nOverall Accuracy: {accuracy:.4f}")

    print("Generating visualizations...")
    plt.figure(figsize=(20, 8))

    print("- Creating training set visualization...")
    plt.subplot(1, 4, 1)
    tsne = TSNE(n_components=2, random_state=42)
    X_train_tsne = tsne.fit_transform(X_train_scaled)
    plt.scatter(X_train_tsne[y_train == 0, 0], X_train_tsne[y_train == 0, 1],
                c='lightcoral', marker='o', label='Train Negative', alpha=0.6)
    plt.scatter(X_train_tsne[y_train == 1, 0], X_train_tsne[y_train == 1, 1],
                c='lightgreen', marker='^', label='Train Positive', alpha=0.6)
    plt.title('Training Set Visualization')
    plt.legend()

    print("- Creating test set visualization...")
    plt.subplot(1, 4, 2)
    X_test_tsne = tsne.fit_transform(X_test_scaled)
    scatter = plt.scatter(X_test_tsne[:, 0], X_test_tsne[:, 1],
                          c=y_prob[:, 1], cmap='RdYlBu',
                          marker='o', alpha=0.6)
    plt.colorbar(scatter, label='Prediction Probability')
    plt.title('Test Set Visualization')

    print("- Creating confusion matrix plot...")
    plt.subplot(1, 4, 3)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')

    if feature_importance is not None:
        print("- Creating feature importance plot...")
        plt.subplot(1, 4, 4)
        importance_df = pd.DataFrame({
            'feature': range(len(feature_importance)),
            'importance': feature_importance
        })
        importance_df = importance_df.sort_values('importance', ascending=False).head(20)
        sns.barplot(x='importance', y='feature', data=importance_df)
        plt.title('Top 20 Feature Importance')

    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, 'visualization.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print("Saving detailed predictions...")
    results_df = pd.DataFrame({
        'True_Label': y_test,
        'Predicted_Label': y_pred,
        'Probability_Class_0': y_prob[:, 0],
        'Probability_Class_1': y_prob[:, 1]
    })
    results_df.to_csv(os.path.join(result_dir, 'detailed_predictions.csv'), index=False)

    elapsed_time = time.time() - start_time
    print(f"\nResults saved in {elapsed_time:.2f} seconds")
    return result_dir


def main():
    total_start_time = time.time()
    try:
        # 数据准备
        all_tokens, all_labels, test_tokens, test_labels = prepare_data()
        w2v_model = train_word2vec(all_tokens)

        print("\nConverting documents to vectors...")
        X_train = []
        print("Processing training documents...")
        for doc in tqdm(all_tokens, desc="Converting training documents"):
            X_train.append(get_document_vector(doc, w2v_model))
        X_train = np.array(X_train)

        print("\nProcessing test documents...")
        X_test = []
        for doc in tqdm(test_tokens, desc="Converting test documents"):
            X_test.append(get_document_vector(doc, w2v_model))
        X_test = np.array(X_test)

        y_train = np.array(all_labels)
        y_test = np.array(test_labels)

        print("\nScaling features...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 训练XGBoost模型
        xgb_model = optimize_xgboost_parameters(X_train_scaled, y_train)

        print("\nMaking predictions...")
        y_pred = xgb_model.predict(X_test_scaled)
        y_prob = xgb_model.predict_proba(X_test_scaled)

        feature_importance = xgb_model.feature_importances_

        result_dir = save_results(y_test, y_pred, y_prob, X_train_scaled, y_train,
                                  X_test_scaled, feature_importance)

        print(f"\nResults have been saved to: {result_dir}")

        print("\nSaving models...")
        model_path = os.path.join(result_dir, 'xgboost_model.pkl')
        w2v_path = os.path.join(result_dir, 'word2vec_model.bin')

        with open(model_path, 'wb') as f:
            pickle.dump({'xgboost': xgb_model, 'scaler': scaler}, f)
        w2v_model.save(w2v_path)

        total_time = time.time() - total_start_time
        print(f"\nTotal execution time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")

    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        raise


if __name__ == "__main__":
    main()