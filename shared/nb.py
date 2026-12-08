"""讲义页面里用的小工具：把表格和代码文件输出成 Markdown（配合 #| output: asis 使用）。"""
from pathlib import Path


def table(header, rows, align=None):
    """打印一张 Markdown 表格。align 是每列的 'l' / 'r' / 'c'，默认第一列左对齐、其余右对齐。"""
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = {"l": ":---", "r": "---:", "c": ":---:"}
    lines = ["| " + " | ".join(map(str, header)) + " |",
             "| " + " | ".join(sep[a] for a in align) + " |"]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    print("\n".join(lines) + "\n")


def show_code(path, lang=None, title=None):
    """把一个代码文件原样打印成带语法高亮的代码块（单一来源：讲义里展示的就是仓库里的文件）。"""
    p = Path(path)
    lang = lang or {".py": "python", ".hpp": "cpp", ".cpp": "cpp", ".h": "cpp"}.get(p.suffix, "")
    attr = f'{{.{lang} filename="{title or p.name}"}}'
    print(f"```{attr}\n{p.read_text(encoding='utf-8').rstrip()}\n```\n")
