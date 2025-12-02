# encoding=utf-8
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn, optim
from transformers import BertTokenizer, BertModel
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import chardet

# 使用GPU如果可用，否则使用CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 自动检测文件编码
def detect_encoding(file_path):
    with open(file_path, 'rb') as file:
        raw_data = file.read(10000)  # 读取文件的前10000字节进行检测
    result = chardet.detect(raw_data)
    return result['encoding']

# 加载正负样本数据
def load_data(positive_path, negative_path):
    """ 加载正负样本数据，自动检测编码并处理读取错误。 """
    def read_file_with_fallback(file_path):
        encoding = detect_encoding(file_path)
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                return f.readlines()
        except (UnicodeDecodeError, LookupError):
            for fallback_encoding in ['utf-8', 'gbk', 'latin1', 'big5']:
                try:
                    with open(file_path, 'r', encoding=fallback_encoding) as f:
                        return f.readlines()
                except (UnicodeDecodeError, LookupError):
                    continue
            raise ValueError(f"无法读取文件 {file_path}，所有尝试的编码均失败。")

    # 读取正负样本文件
    positive_titles = read_file_with_fallback(positive_path)[:5000]
    negative_titles = read_file_with_fallback(negative_path)[:5000]

    return positive_titles, negative_titles

# 定义自定义数据集
class CustomDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, clazz):
        self.clazz = clazz
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = self.texts[item]
        label = self.labels[item]
        label = self.clazz.index(label)
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=64,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# 定义LSTM的BERT分类器
class BERTClassifier(nn.Module):
    def __init__(self, pretrained_model_name, num_classes):
        super(BERTClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(pretrained_model_name)
        self.lstm = nn.LSTM(self.bert.config.hidden_size, 128, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.linear = nn.Linear(128, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state
        lstm_output, (hidden, cell) = self.lstm(sequence_output)
        lstm_output = lstm_output[:, -1, :]  # 使用最后一个时间步的输出
        pooled_output = self.dropout(lstm_output)
        return self.linear(pooled_output)

def train(dataloader, model, optimizer, criterion, epoch, batch_log_interval):
    model.train()
    total_loss = 0
    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        if (batch_idx + 1) % batch_log_interval == 0:
            print(f'Epoch [{epoch + 1}], Batch [{batch_idx + 1}], Loss: {total_loss / (batch_idx + 1):.4f}')

    return total_loss / len(dataloader)

def evaluate(dataloader, model, criterion):
    model.eval()
    total_loss = 0
    total_correct = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return total_loss / len(dataloader), total_correct / len(dataloader.dataset), all_preds, all_labels

# 主函数
def main():
    # 文件路径
    positive_path = r"./数据集/python/positive_trainingSet"
    negative_path = r"./数据集/python/negative_trainingSet"
    pretrain_path = './Bert模型'

    # 加载数据
    positive_titles, negative_titles = load_data(positive_path, negative_path)
    texts = positive_titles + negative_titles
    labels = ['positive'] * len(positive_titles) + ['negative'] * len(negative_titles)

    pretrained_model_name = pretrain_path
    epochs = 10
    batch_size = 128
    lr = 5e-5
    batch_log_interval = 10
    print(device)

    clazz = list(set(labels))
    num_classes = len(clazz)
    print(clazz)

    tokenizer = BertTokenizer.from_pretrained(pretrained_model_name)

    # 划分数据集
    train_texts, val_texts, train_labels, val_labels = train_test_split(texts, labels, test_size=0.2, random_state=2020)

    # 创建数据集和数据加载器
    train_dataset = CustomDataset(train_texts, train_labels, tokenizer, clazz)
    val_dataset = CustomDataset(val_texts, val_labels, tokenizer, clazz)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # 初始化模型，优化器，损失函数
    model = BERTClassifier(pretrained_model_name=pretrained_model_name, num_classes=num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    print("训练开始...")
    # 训练模型
    for epoch in range(epochs):
        train_loss = train(train_loader, model, optimizer, criterion, epoch, batch_log_interval)
        val_loss, val_accuracy, val_preds, val_labels = evaluate(val_loader, model, criterion)
        print(f"Epoch {epoch + 1} | Train Loss: {train_loss:.3f} | Val Loss: {val_loss:.3f} | Val Accuracy: {val_accuracy:.3f}")

    # 打印分类报告和混淆矩阵
    print(f"\nFinal Validation Accuracy: {val_accuracy:.2f}")
    print("Classification Report:")
    print(classification_report(val_labels, val_preds, target_names=clazz))
    print("Confusion Matrix:")
    print(confusion_matrix(val_labels, val_preds))

if __name__ == "__main__":
    main()
