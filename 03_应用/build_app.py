# 《人工智能工具应用实践》期末大作业 · 题目E · 作者：作者信息见提交材料
# 生成单文件 index.html：把 template.html、src/*.css、src/*.js 和 app_data.json 全部内联。
# 用法：/opt/office-venv/bin/python build_app.py
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def inline_script(text, name):
    # </script 会提前结束 <script> 标签，这类文本必须不出现
    if re.search(r"</script", text, re.I):
        sys.exit(f"错误：{name} 里含有 </script，无法内联")
    return text


def main():
    template = read("template.html")

    # 样式：src/ 下所有 css，按文件名排序
    css = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "src").glob("*.css")))

    # 脚本：scoring.js 必须在 app.js 之前（app.js 用到它的函数）
    scoring_js = inline_script(read("src/scoring.js"), "scoring.js")
    app_js = inline_script(read("src/app.js"), "app.js")

    # 数据：重新压缩成紧凑 JSON；'</' 转成 '<\/'（JSON 合法转义），避免被当成标签结束
    data = json.loads(read("app_data.json"))
    data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    for marker in ("/*{{CSS}}*/", "/*{{SCORING_JS}}*/", "/*{{APP_JS}}*/", "{{DATA}}"):
        if template.count(marker) != 1:
            sys.exit(f"错误：模板里应恰有 1 个占位符 {marker}，实际 {template.count(marker)} 个")

    html = (template
            .replace("/*{{CSS}}*/", css)
            .replace("/*{{SCORING_JS}}*/", scoring_js)
            .replace("/*{{APP_JS}}*/", app_js)
            .replace("{{DATA}}", data_json))

    # 离线自检：不得引用任何外部资源（网址、外链样式/脚本、@import、url()）
    if re.search(r"https?://|<link[^>]+href|<script[^>]+src=|@import|url\(", html, re.I):
        sys.exit("错误：生成结果里发现外部资源引用")

    out = ROOT / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"已生成 {out}（{out.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
