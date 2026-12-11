"""讲义里展示项目代码的小工具：代码直接从 project/ 里的原文件读出来，所以页面上看到的就是真实代码。"""
from pathlib import Path

P = Path(__file__).resolve().parent / "project"
D = Path(__file__).resolve().parent / "derived"
LANG = {".py": "python", ".tpu": "python", ".mjs": "javascript", ".md": "markdown"}


def _fence(text, lang, title):
    attr = f'{{.{lang} filename="{title}"}}' if title else f"{{.{lang}}}"
    print(f"```{attr}\n{text.rstrip()}\n```\n")


def code(rel, title=None):
    """整份文件。"""
    p = P / rel
    _fence(p.read_text(encoding="utf-8"), LANG.get(p.suffix, ""), title or rel)


def lines(rel, a, b, title=None):
    """第 a 到第 b 行（从 1 数，含两端）。"""
    p = P / rel
    L = p.read_text(encoding="utf-8").splitlines()[a - 1:b]
    _fence("\n".join(L), LANG.get(p.suffix, ""), title or f"{rel}（第 {a}–{b} 行）")


def between(rel, start, end=None, title=None, include_end=False):
    """从包含 start 的那一行，到包含 end 的那一行之前（end=None 表示到文件尾）。"""
    p = P / rel
    L = p.read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(L) if start in l)
    j = len(L) if end is None else next(k for k, l in enumerate(L) if k > i and end in l) + (1 if include_end else 0)
    _fence("\n".join(L[i:j]), LANG.get(p.suffix, ""), title or f"{rel}（第 {i + 1}–{j} 行）")


def trace(name, a=None, b=None):
    """模拟器的真实时钟轨迹（derived/trace_*.txt）的一段。"""
    L = (D / name).read_text(encoding="utf-8").splitlines()
    print("```{.text filename=\"模拟器输出：" + name + "\"}\n" + "\n".join(L[a:b]) + "\n```\n")


def trace_clocks(name, c_from, c_to):
    """轨迹里时钟在 [c_from, c_to] 之间的行（含中间的省略标记）。"""
    L = (D / name).read_text(encoding="utf-8").splitlines()

    def clk(line):
        h = line.split("|")[0].strip()
        return int(h) if h.isdigit() else None

    idx = [i for i, l in enumerate(L) if clk(l) is not None and c_from <= clk(l) <= c_to]
    body = L[idx[0]:idx[-1] + 1]
    print("```{.text filename=\"模拟器输出：" + name + "\"}\n" + L[0] + "\n" + "\n".join(body) + "\n```\n")
