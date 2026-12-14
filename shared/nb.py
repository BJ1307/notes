"""讲义页面里用的小工具：把表格和代码文件输出成 Markdown（配合 #| output: asis 使用）。"""
import re
from pathlib import Path


def _cell(x):
    """表格单元格里的竖线会被当成分列符，所以要转义：普通文字里写成 \\|，公式里换成 \\vert（\\| 换成 \\Vert）。"""
    s = str(x)
    if "|" not in s:
        return s
    out = []
    for part in re.split(r"(`[^`]*`|\$[^$]*\$)", s):
        if part.startswith("`"):
            out.append(part)
        elif len(part) > 1 and part.startswith("$") and part.endswith("$"):
            out.append(part.replace("\\|", "\\Vert ").replace("|", "\\vert "))
        else:
            out.append(part.replace("|", "\\|"))
    return "".join(out)


def table(header, rows, align=None):
    """打印一张 Markdown 表格。align 是每列的 'l' / 'r' / 'c'，默认第一列左对齐、其余右对齐。单元格里的竖线会自动转义。"""
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = {"l": ":---", "r": "---:", "c": ":---:"}
    lines = ["| " + " | ".join(map(_cell, header)) + " |",
             "| " + " | ".join(sep[a] for a in align) + " |"]
    lines += ["| " + " | ".join(map(_cell, r)) + " |" for r in rows]
    print("\n".join(lines) + "\n")


def show_code(path, lang=None, title=None):
    """把一个代码文件原样打印成带语法高亮的代码块（单一来源：讲义里展示的就是仓库里的文件）。"""
    p = Path(path)
    lang = lang or {".py": "python", ".hpp": "cpp", ".cpp": "cpp", ".h": "cpp"}.get(p.suffix, "")
    attr = f'{{.{lang} filename="{title or p.name}"}}'
    print(f"```{attr}\n{p.read_text(encoding='utf-8').rstrip()}\n```\n")


def show_block(path, prefix, lang=None, title=None):
    """只打印文件里的一段：从第一行以 prefix 开头的行起，到下一个顶格的 “}” 行（含）为止。用来逐段讲解一个较长的源文件。"""
    p = Path(path)
    lines = p.read_text(encoding="utf-8").split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith(prefix))
    end = next(j for j in range(start, len(lines)) if lines[j].startswith("}"))
    lang = lang or {".py": "python", ".hpp": "cpp", ".cpp": "cpp", ".h": "cpp"}.get(p.suffix, "")
    attr = f'{{.{lang} filename="{title or p.name}（第 {start + 1}–{end + 1} 行）"}}'
    print(f"```{attr}\n" + "\n".join(lines[start:end + 1]) + "\n```\n")

