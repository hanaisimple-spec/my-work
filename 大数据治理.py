import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # 也可尝试 'STHeiti'、'PingFang SC'
plt.rcParams['axes.unicode_minus'] = False

labels = ['系统口径冲突', '指标定义不清', '权限不清']
before = [20, 18, 15]
after = [5, 3, 4]
x = range(len(labels))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar([i - width/2 for i in x], before, width=width, label='治理前')
plt.bar([i + width/2 for i in x], after, width=width, label='治理后')
plt.xticks(x, labels)
plt.ylabel("问题项数量")
plt.title("图3 信息孤岛治理前后典型问题数量对比（模拟基于IBM案例）")
plt.legend()
plt.tight_layout()
plt.savefig("图3_治理前后问题数量对比.png")
plt.show()
