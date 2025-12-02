# 导入必要的库
import pandas as pd
import matplotlib.pyplot as plt

# 文件路径（请修改为您的本地路径）
file1_path = '/Users/hanasimple/Desktop/学习/金融统计学/上证50_PE-TTM_市值加权_10年.csv'
file2_path = '/Users/hanasimple/Desktop/学习/金融统计学/上证指数_PE-TTM_市值加权_10年.csv'
file3_path = '/Users/hanasimple/Desktop/学习/金融统计学/上证中小_PE-TTM_市值加权_10年.csv'

# 加载数据
shanghai_50 = pd.read_csv(file1_path)
shanghai_index = pd.read_csv(file2_path)
shanghai_sme = pd.read_csv(file3_path)

# 数据预处理
shanghai_50['日期'] = pd.to_datetime(shanghai_50['日期'], errors='coerce')
shanghai_index['日期'] = pd.to_datetime(shanghai_index['日期'], errors='coerce')
shanghai_sme['日期'] = pd.to_datetime(shanghai_sme['日期'], errors='coerce')

shanghai_50 = shanghai_50.dropna(subset=['日期']).sort_values(by='日期')
shanghai_index = shanghai_index.dropna(subset=['日期']).sort_values(by='日期')
shanghai_sme = shanghai_sme.dropna(subset=['日期']).sort_values(by='日期')

# 定义事件日期
event_date = pd.to_datetime("2015-06-15")

# 按事件日期划分数据
shanghai_50_pre = shanghai_50[shanghai_50['日期'] < event_date]
shanghai_50_post = shanghai_50[shanghai_50['日期'] >= event_date]

shanghai_index_pre = shanghai_index[shanghai_index['日期'] < event_date]
shanghai_index_post = shanghai_index[shanghai_index['日期'] >= event_date]

shanghai_sme_pre = shanghai_sme[shanghai_sme['日期'] < event_date]
shanghai_sme_post = shanghai_sme[shanghai_sme['日期'] >= event_date]

# 描述性统计函数
def calculate_descriptive_stats(df, column):
    return {
        "Mean": df[column].mean(),
        "Median": df[column].median(),
        "StdDev": df[column].std(),
        "Min": df[column].min(),
        "Max": df[column].max()
    }

# 计算描述性统计
stats_50_pre = calculate_descriptive_stats(shanghai_50_pre, '收盘点位')
stats_50_post = calculate_descriptive_stats(shanghai_50_post, '收盘点位')

stats_index_pre = calculate_descriptive_stats(shanghai_index_pre, '收盘点位')
stats_index_post = calculate_descriptive_stats(shanghai_index_post, '收盘点位')

stats_sme_pre = calculate_descriptive_stats(shanghai_sme_pre, '收盘点位')
stats_sme_post = calculate_descriptive_stats(shanghai_sme_post, '收盘点位')

# 打印统计结果
print("SSE 50 Pre-event Statistics:", stats_50_pre)
print("SSE 50 Post-event Statistics:", stats_50_post)
print("SSE Index Pre-event Statistics:", stats_index_pre)
print("SSE Index Post-event Statistics:", stats_index_post)
print("SSE SME Pre-event Statistics:", stats_sme_pre)
print("SSE SME Post-event Statistics:", stats_sme_post)

# 准备描述性统计表格
descriptive_stats = {
    "SSE 50 (Pre)": stats_50_pre,
    "SSE 50 (Post)": stats_50_post,
    "SSE Index (Pre)": stats_index_pre,
    "SSE Index (Post)": stats_index_post,
    "SSE SME (Pre)": stats_sme_pre,
    "SSE SME (Post)": stats_sme_post
}
descriptive_stats_df = pd.DataFrame(descriptive_stats).T

# 导出描述性统计到 CSV 文件
output_csv_path = '/Users/hanasimple/Desktop/学习/金融统计学/descriptive_statistics.csv'
descriptive_stats_df.to_csv(output_csv_path, index=True)
print(f"Descriptive statistics saved to {output_csv_path}")

# 准备箱线图数据
boxplot_data_pre = {
    "SSE 50 (Pre)": shanghai_50_pre['收盘点位'],
    "SSE Index (Pre)": shanghai_index_pre['收盘点位'],
    "SSE SME (Pre)": shanghai_sme_pre['收盘点位']
}

boxplot_data_post = {
    "SSE 50 (Post)": shanghai_50_post['收盘点位'],
    "SSE Index (Post)": shanghai_index_post['收盘点位'],
    "SSE SME (Post)": shanghai_sme_post['收盘点位']
}

# 绘制美化后的箱线图
plt.figure(figsize=(10, 6))
plt.boxplot(boxplot_data_pre.values(), patch_artist=True, labels=boxplot_data_pre.keys())
plt.title('Volatility Before the Event (Boxplot)', fontsize=14)
plt.ylabel('Closing Price', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
pre_event_boxplot_path = '/Users/hanasimple/Desktop/学习/金融统计学/pre_event_volatility_boxplot.png'
plt.savefig(pre_event_boxplot_path)
plt.show()
print(f"Pre-event boxplot saved to {pre_event_boxplot_path}")

plt.figure(figsize=(10, 6))
plt.boxplot(boxplot_data_post.values(), patch_artist=True, labels=boxplot_data_post.keys())
plt.title('Volatility After the Event (Boxplot)', fontsize=14)
plt.ylabel('Closing Price', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
post_event_boxplot_path = '/Users/hanasimple/Desktop/学习/金融统计学/post_event_volatility_boxplot.png'
plt.savefig(post_event_boxplot_path)
plt.show()
print(f"Post-event boxplot saved to {post_event_boxplot_path}")