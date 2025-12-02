import pandas as pd

# 文件路径
file1_path = '/Users/hanasimple/Desktop/学习/金融统计学/上证50_PE-TTM_市值加权_10年.csv'
file2_path = '/Users/hanasimple/Desktop/学习/金融统计学/上证指数_PE-TTM_市值加权_10年.csv'
file3_path = '/Users/hanasimple/Desktop/学习/金融统计学/上证中小_PE-TTM_市值加权_10年.csv'

# 数据加载
shanghai_50 = pd.read_csv(file1_path)
shanghai_index = pd.read_csv(file2_path)
shanghai_sme = pd.read_csv(file3_path)

# 数据预处理
for df in [shanghai_50, shanghai_index, shanghai_sme]:
    df['日期'] = pd.to_datetime(df['日期'], errors='coerce')  # 确保日期格式正确
    df.dropna(subset=['日期'], inplace=True)  # 去除无效日期
    df.sort_values(by='日期', inplace=True)  # 按日期排序

# 定义事件窗口和基准日期
event_date = pd.to_datetime("2015-06-15")  # 事件日期为去杠杆政策发布日期
event_window = 10  # 事件窗口为 [-10, +10]，即事件日前后各10个交易日

# 定义收益率计算函数
def calculate_returns(df):
    df = df.copy()
    df['Return'] = df['收盘点位'].pct_change()  # 计算每日收益率
    return df

# 定义异常收益计算函数
def calculate_abnormal_returns(target_df, benchmark_df):
    target_df = target_df.merge(benchmark_df[['日期', 'Return']], on='日期', suffixes=('', '_benchmark'))
    target_df['AR'] = target_df['Return'] - target_df['Return_benchmark']
    return target_df

# 定义累计收益计算函数
def calculate_cumulative_returns(df, column, window):
    df = df.copy()
    df['CAR'] = df[column].rolling(window=2 * window + 1, min_periods=1, center=True).sum()
    return df

# 计算收益率
shanghai_50 = calculate_returns(shanghai_50)
shanghai_index = calculate_returns(shanghai_index)
shanghai_sme = calculate_returns(shanghai_sme)

# 计算异常收益（仅上证50和上证中小）
shanghai_50 = calculate_abnormal_returns(shanghai_50, shanghai_index)
shanghai_sme = calculate_abnormal_returns(shanghai_sme, shanghai_index)

# 提取事件窗口内的数据
window_mask = (shanghai_index['日期'] >= event_date - pd.Timedelta(days=event_window)) & (
    shanghai_index['日期'] <= event_date + pd.Timedelta(days=event_window)
)

shanghai_50_event = shanghai_50.loc[window_mask]  # 上证50事件窗口
shanghai_index_event = shanghai_index.loc[window_mask]  # 上证指数事件窗口
shanghai_sme_event = shanghai_sme.loc[window_mask]  # 上证中小事件窗口

# 计算累计异常收益（CAR）
shanghai_50_event = calculate_cumulative_returns(shanghai_50_event, 'AR', event_window)  # 用异常收益计算
shanghai_sme_event = calculate_cumulative_returns(shanghai_sme_event, 'AR', event_window)  # 用异常收益计算
shanghai_index_event = calculate_cumulative_returns(shanghai_index_event, 'Return', event_window)  # 用基准收益计算

# 保存事件窗口分析结果
output_path_50 = '/Users/hanasimple/Desktop/学习/金融统计学/shanghai_50_event_results.csv'
output_path_index = '/Users/hanasimple/Desktop/学习/金融统计学/shanghai_index_event_results.csv'
output_path_sme = '/Users/hanasimple/Desktop/学习/金融统计学/shanghai_sme_event_results.csv'

shanghai_50_event[['日期', 'Return', 'AR', 'CAR']].to_csv(output_path_50, index=False)
shanghai_index_event[['日期', 'Return', 'CAR']].to_csv(output_path_index, index=False)  # 基准无AR
shanghai_sme_event[['日期', 'Return', 'AR', 'CAR']].to_csv(output_path_sme, index=False)

print(f"上证50事件窗口分析结果已保存到 {output_path_50}")
print(f"上证指数事件窗口分析结果已保存到 {output_path_index}")
print(f"上证中小企业事件窗口分析结果已保存到 {output_path_sme}")