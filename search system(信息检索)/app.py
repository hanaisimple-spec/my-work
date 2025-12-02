from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_from_directory,
)
from whoosh.index import open_dir
from whoosh.qparser import MultifieldParser
import os

app = Flask(__name__)

# PDF 文件存储路径
pdf_folder = "/Users/hanasimple/Desktop/学习/信息检索/pdf_files"
index_dir = "indexdir"
ix = open_dir(index_dir)


def search_index(query_str, page=1, per_page=10):
    results_data = []
    start = (page - 1) * per_page
    end = start + per_page

    with ix.searcher() as searcher:
        # 使用 MultifieldParser 解析查询
        parser = MultifieldParser(
            ["title", "authors", "fulltext"],
            ix.schema,
            fieldboosts={"title": 2.0, "authors": 1.5},
        )
        query = parser.parse(query_str)

        # 搜索并获取所有结果
        all_results = searcher.search(query, limit=None)
        total_results = len(all_results)

        # 对结果进行手动分页
        paginated_results = all_results[start:end]

        for result in paginated_results:
            # 只获取文件名，不包含路径，并替换扩展名
            filename = os.path.basename(result.get("path", "N/A")).replace(
                ".xml", ".pdf"
            )
            pdf_path = f"{pdf_folder}/{filename}"  # 构建完整路径

            result_data = {
                "title": result.get("title", "N/A"),
                "authors": result.get("authors", "N/A"),
                "date": result.get("date", "N/A"),
                "affiliation": result.get("affiliation", "N/A"),
                "address": result.get("address", "N/A"),
                "path": pdf_path,  # PDF 文件完整路径
                "relative_path": filename,  # 用于打开 PDF 的相对路径
                "highlight": result.highlights("fulltext"),
                "score": result.score,
            }
            results_data.append(result_data)

    return results_data, total_results


# 路由：主页，显示搜索表单
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        query = request.form.get("query")
        return redirect(url_for("search", query=query, page=1))
    return render_template("index.html")


# 路由：搜索结果，包含分页功能
@app.route("/search")
def search():
    query = request.args.get("query")
    page = int(request.args.get("page", 1))
    per_page = 10
    results, total_results = search_index(query, page, per_page)
    total_pages = (total_results + per_page - 1) // per_page
    return render_template(
        "results.html",
        query=query,
        results=results,
        page=page,
        total_pages=total_pages,
        total_results=total_results,
    )


# 路由：提供 PDF 文件
@app.route("/pdf_files/<path:filename>")
def pdf_files(filename):
    return send_from_directory(pdf_folder, filename)


if __name__ == "__main__":
    app.run(debug=True)
