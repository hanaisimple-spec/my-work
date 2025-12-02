import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ✅ 设置 macOS 中文字体
plt.rcParams['font.family'] = 'Heiti TC'

# 创建图
fig, ax = plt.subplots(figsize=(12, 10))
ax.axis('off')

# 定义节点文本与坐标
nodes = {
    "start": ("开始：读取数据集", (0.5, 0.95)),
    "preprocess": ("数据预处理\n• 缺失值填充\n• 特征编码\n• 时间变量处理", (0.5, 0.82)),
    "feature": ("特征工程\n• 构造行为变量\n• 分箱与标准化", (0.5, 0.7)),
    "eda": ("可视化分析\n• 违约与数值特征关系\n• 类别分布检查", (0.2, 0.6)),
    "modeling": ("模型构建与训练\n• Logistic回归\n• 随机森林\n• LightGBM", (0.5, 0.56)),
    "validation": ("模型评估与调参\n• 交叉验证\n• AUC评估\n• 超参数搜索", (0.5, 0.42)),
    "shap": ("模型可解释性分析\n• 特征重要性排序\n• SHAP值解释", (0.8, 0.42)),
    "predict": ("测试集预测输出\n• 结果格式：id + isDefault", (0.5, 0.28)),
    "end": ("结束：提交结果", (0.5, 0.14)),
}

# 绘制框与文字
for key, (text, (x, y)) in nodes.items():
    ax.add_patch(patches.FancyBboxPatch((x-0.2, y-0.03), 0.4, 0.06,
                                         boxstyle="round,pad=0.01", edgecolor="black", facecolor="lightblue"))
    ax.text(x, y, text, ha='center', va='center', fontsize=10)

# 定义箭头绘制函数
def draw_arrow(start, end):
    x1, y1 = nodes[start][1]
    x2, y2 = nodes[end][1]
    ax.annotate('', xy=(x2, y2+0.03), xytext=(x1, y1-0.03),
                arrowprops=dict(arrowstyle='->', lw=1.5))

# 定义连接流程
arrow_flows = [
    ("start", "preprocess"),
    ("preprocess", "feature"),
    ("feature", "eda"),
    ("feature", "modeling"),
    ("eda", "modeling"),
    ("modeling", "validation"),
    ("validation", "predict"),
    ("validation", "shap"),
    ("predict", "end")
]

# 绘制所有箭头
for s, e in arrow_flows:
    draw_arrow(s, e)

# 添加标题
plt.title("贷款违约预测实验技术流程图", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
