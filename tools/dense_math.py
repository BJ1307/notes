"""找出“很多行内公式挤在一段里”的段落（金标准要求推导拆成一行一步的独立公式）。

用法：python3 tools/dense_math.py [页面目录 ...]   不给参数就扫描全部 problems/*/index.qmd
判定：一个段落（或列表项）里有 ≥ 3 个“像推导一步”的行内公式（一串等号/不等号连起来，或者带等号的长公式），
或者行内公式合计超过 90 个字符。单独一个短的结论或条件（比如 $x > 0$、$a = 3$、$x \approx 1.58$）不算推导。
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INLINE = re.compile(r"(?<![\\$])\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)")
STEP = re.compile(r"(?<![<>!\\])=|\\iff|\\Rightarrow|\\approx")
INEQ = re.compile(r"\\le|\\ge|<|>")


def blocks(text):
    """按空行和列表项切段，跳过代码块、独立公式、表格、标题。"""
    out, cur, start = [], [], 0
    fence = math = False
    for i, line in enumerate(text.split("\n"), 1):
        s = line.strip()
        if s.startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        if s.startswith("$$"):
            math = not math if s.count("$$") == 1 else math
            if cur:
                out.append((start, " ".join(cur))); cur = []
            continue
        if math:
            continue
        new_item = re.match(r"^(\s*[-*]|\s*\d+\.)\s", line)
        if not s or s.startswith(("|", "#", ":::", "<", ">")) or new_item:
            if cur:
                out.append((start, " ".join(cur))); cur = []
            if not s or s.startswith(("|", "#", ":::", "<")):
                continue
        if not cur:
            start = i
        cur.append(s)
    if cur:
        out.append((start, " ".join(cur)))
    return out


def dense(par):
    ms = INLINE.findall(par)
    rel = sum(1 for m in ms if len(STEP.findall(m)) + len(INEQ.findall(m)) >= 2
              or ((STEP.search(m) or INEQ.search(m)) and len(m) > 25))
    return rel >= 3 or sum(len(m) for m in ms) > 90, rel, sum(len(m) for m in ms)


def scan(path):
    text = Path(path).read_text()
    body = text.split("\n---\n", 1)[1] if text.startswith("---") else text
    off = text[: len(text) - len(body)].count("\n")
    return [(ln + off, rel, ch, par) for ln, par in blocks(body) for d, rel, ch in [dense(par)] if d]


if __name__ == "__main__":
    pages = [Path(p) / "index.qmd" for p in sys.argv[1:]] or sorted((ROOT / "problems").glob("*/index.qmd"))
    total = 0
    for p in pages:
        hits = scan(p)
        total += len(hits)
        if hits:
            print(f"{len(hits):3d}  {p.parent.name}  " + " ".join(str(h[0]) for h in hits))
    print("合计", total, "段")
