import pandas as pd

# 使用正确的路径，记得加引号
file_path = r"/Users/hanasimple/PycharmProjects/pythonProject/标题错误分类系统(信息检索)/data/testSet-1000.xlsx"

# 读取Excel文件
data = pd.read_excel(file_path)

# 保存为CSV文件
csv_path = r"/Users/hanasimple/PycharmProjects/pythonProject/标题错误分类系统(信息检索)/data/testSet-1000.csv"
data.to_csv(csv_path, index=False)

print("文件已成功转换为CSV格式！")