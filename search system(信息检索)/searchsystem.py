import os
import xml.etree.ElementTree as ET
from whoosh.index import create_in
from whoosh.fields import Schema, TEXT, ID
from whoosh.qparser import QueryParser

# 定义索引的字段
schema = Schema(
    title=TEXT(stored=True),
    authors=TEXT(stored=True),
    date=TEXT(stored=True),
    affiliation=TEXT(stored=True),
    address=TEXT(stored=True),
    fulltext=TEXT(stored=True),
    path=ID(stored=True, unique=True),
)

# 创建索引目录
index_dir = "indexdir"
if not os.path.exists(index_dir):
    os.mkdir(index_dir)

ix = create_in(index_dir, schema)

# 加载并索引 XML 文件
hml_folder = "/Users/hanasimple/Desktop/学习/信息检索/fuck"

with ix.writer() as writer:
    for filename in os.listdir(hml_folder):
        if filename.endswith(".xml"):
            filepath = os.path.join(hml_folder, filename)
            try:
                tree = ET.parse(filepath)
                root = tree.getroot()
                ns = {"tei": "http://www.tei-c.org/ns/1.0"}  # 定义命名空间

                # 提取元数据
                title = (
                    root.find(".//tei:titleStmt/tei:title", ns).text
                    if root.find(".//tei:titleStmt/tei:title", ns) is not None
                    else ""
                )

                # 提取作者信息（多个作者）
                authors = []
                for author in root.findall(".//tei:author/tei:persName", ns):
                    forenames = author.findall("tei:forename", ns)
                    surname = (
                        author.find("tei:surname", ns).text
                        if author.find("tei:surname", ns)
                        else ""
                    )
                    author_name = (
                        " ".join([fn.text for fn in forenames if fn.text])
                        + " "
                        + surname
                    )
                    authors.append(author_name.strip())
                authors = ", ".join(authors)  # 合并所有作者

                # 提取日期信息
                date = (
                    root.find(".//tei:imprint/tei:date", ns).text
                    if root.find(".//tei:imprint/tei:date", ns) is not None
                    else ""
                )

                # 提取机构信息
                affiliation = []
                for org in root.findall(".//tei:affiliation/tei:orgName", ns):
                    if org.text:
                        affiliation.append(org.text)
                affiliation = ", ".join(affiliation)

                # 提取地址信息
                address_parts = []
                for addr in root.findall(".//tei:address/*", ns):
                    if addr.text:
                        address_parts.append(addr.text)
                address = ", ".join(address_parts)

                # 提取全文
                fulltext_elements = root.findall(".//tei:body//tei:p", ns)
                fulltext = "\n".join([p.text for p in fulltext_elements if p.text])

                # 将文档添加到索引
                writer.add_document(
                    title=title,
                    authors=authors,
                    date=date,
                    affiliation=affiliation,
                    address=address,
                    fulltext=fulltext,
                    path=filepath,
                )
                print(f"成功索引文件: {filename}")
            except ET.ParseError:
                print(f"无法解析的 XML 文件: {filename}")
            except Exception as e:
                print(f"处理文件 {filename} 时出错: {e}")
print("索引创建完成！")


# 定义搜索功能
def search_index(query_str, field="fulltext"):
    print(f"查询内容: {query_str}，查询字段: {field}")
    with ix.searcher() as searcher:
        query = QueryParser(field, ix.schema).parse(query_str)
        results = searcher.search(query, limit=10)

        print(f"找到 {len(results)} 条结果：")
        for result in results:
            # 使用 try-except 来处理缺失字段
            try:
                print("标题:", result["title"] if "title" in result else "N/A")
                print("作者:", result["authors"] if "authors" in result else "N/A")
                print("日期:", result["date"] if "date" in result else "N/A")
                print(
                    "机构:", result["affiliation"] if "affiliation" in result else "N/A"
                )
                print("地址:", result["address"] if "address" in result else "N/A")
                print("路径:", result["path"] if "path" in result else "N/A")
                print("全文内容:", result.highlights("fulltext"))
            except KeyError as e:
                print(f"字段 {str(e)} 不存在，跳过该字段。")
            print("=" * 40)


# 示例：在标题字段中搜索 "computer"
search_index("computer", field="title")
