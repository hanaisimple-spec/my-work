import os
import requests
import time

# 设置目录路径
pdf_folder = "/Users/hanasimple/Desktop/学习/信息检索/pdf_files"
output_folder = "/Users/hanasimple/Desktop/学习/信息检索/outputone"

# 确保输出目录存在
os.makedirs(output_folder, exist_ok=True)

# GROBID 服务器地址
grobid_url = "http://localhost:8070/api/processFulltextDocument"


def process_pdf(pdf_path, output_path, retries=3):
    """使用 GROBID API 处理 PDF 文件并保存 XML 输出"""
    attempt = 0
    while attempt < retries:
        with open(pdf_path, "rb") as pdf_file:
            response = requests.post(
                grobid_url,
                files={"input": pdf_file},
                headers={"Accept": "application/xml"},
            )

            if response.status_code == 200:
                # 将 XML 内容写入文件
                with open(output_path, "wb") as output_file:
                    output_file.write(response.content)
                print(f"成功处理并保存: {output_path}")
                return True  # 成功处理文件，退出函数
            elif response.status_code == 502:
                print(
                    f"处理失败: {pdf_path} (状态码: {response.status_code})，正在重试... ({attempt + 1}/{retries})"
                )
                time.sleep(2)  # 等待 2 秒后重试
                attempt += 1
            else:
                print(f"处理失败: {pdf_path} (状态码: {response.status_code})")
                break  # 退出循环，不重试
    return False  # 如果重试后仍失败，则返回 False


# 批量处理 PDF 文件
for filename in os.listdir(pdf_folder):
    if filename.endswith(".pdf"):
        pdf_path = os.path.join(pdf_folder, filename)
        output_path = os.path.join(
            output_folder, f"{os.path.splitext(filename)[0]}.xml"
        )
        process_pdf(pdf_path, output_path)
