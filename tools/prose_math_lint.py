"""找出"公式写在句子里"的行：正文（去掉 $...$ 和 `...` 以后）出现等号、不等号或 Unicode 数学符号（√ ² ± ≤ × …），
或者行内 $...$ 里是一段带关系符号的长式子。

用法：python3 tools/prose_math_lint.py problems/<题>/index.qmd [...]
金标准：正文里不允许 Unicode 数学符号，公式一律用 LaTeX；带等号、不等号的式子单独成行写成 $$...$$。
只有很短的条件或结论（$x>0$、$n=100$、$p\\approx0.8$）可以留在行内。每一条输出都要逐条看过。
"""
import re
import sys
from pathlib import Path

UNI = re.compile(r"[=≤≥≈√∑∏²³ⁿ⁻¹⁰₀₁₂ₙ×÷±∞≠→⇒⇔∈]")
REL = re.compile(r"=|\\le(?![a-zA-Z])|\\ge(?![a-zA-Z])|\\approx|<|>|\\in(?![a-zA-Z])|\\to(?![a-zA-Z])|\\Rightarrow|\\sim(?![a-zA-Z])")
n = 0
for path in sys.argv[1:]:
    text = Path(path).read_text()
    body = text.split("\n---\n", 1)[1]
    fence = math = False
    for i, line in enumerate(body.split("\n"), 1):
        s = line.strip()
        if s.startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        if s.startswith("$$"):
            if s.count("$$") == 1:
                math = not math
            continue
        if math or not s or s.startswith(("|", "#", ":::", "<", ">", "- href")):
            continue
        inl = re.findall(r"\$([^$]+)\$", s)
        prose = re.sub(r"`[^`]*`", "", re.sub(r"\$[^$]+\$", "", s))
        prose = re.sub(r"\]\([^)]*\)", "]", re.sub(r"<https?://[^>\s]+>", "", prose))   # 网址里的 = 不是公式
        long_rel = [m for m in inl if len(REL.findall(m)) >= 2 or (REL.search(m) and len(re.sub(r"\\[a-zA-Z]+|[{}\s]", "", m)) > 12)]
        if UNI.search(prose) or long_rel:
            n += 1
            print(f"{path}:{i}: {s[:110]}")
print("flagged", n)
