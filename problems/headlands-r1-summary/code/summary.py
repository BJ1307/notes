"""Headlands 第一轮总结页：从侧栏读出这一轮的所有题，按主题归类，统计每个概念在多少道题里出现。"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

CLUSTERS = {
    "回归与 OLS": [45, 54, 58, 59, 74, 77, 91, 92, 93],
    "概率与统计推断：p 值、检验力、抽样、最优停止": [55, 56, 57, 75, 78, 88, 99],
    "建模流程：特征、评估、选择": [3, 73, 79, 85, 86, 94, 95, 96, 100],
    "时间序列与回测": [46, 97, 98],
    "交易与系统设计": [60, 61, 62, 66, 76],
    "C++ / Python 语言与工程": [52, 53, 63, 64, 67, 68, 80, 81, 83, 84, 87, 89],
    "算法与编程题": [47, 48, 49, 50, 51, 65, 69, 70, 71, 72, 90],
}

CONCEPTS = {
    "R²": r"R²|R\^2|R\^\{2\}",
    "p 值": r"p 值|p-value|p value|\$p\$ 值",
    "标准误": r"标准误",
    "样本外": r"样本外|out-of-sample|out of sample",
    "检验力": r"检验力",
    "过拟合": r"过拟合|overfit",
    "正则化 / Ridge / Lasso": r"正则化|Ridge|Lasso|岭回归",
    "自相关": r"自相关|autocorrel",
    "置信区间": r"置信区间",
    "协方差": r"协方差",
    "夏普": r"夏普|Sharpe",
    "交易成本": r"交易成本|手续费|滑点",
    "异方差": r"异方差|heterosked",
    "多重检验": r"多重检验|Bonferroni|错误发现率|Benjamini",
    "交叉验证": r"交叉验证|cross-valid",
    "最大似然": r"最大似然|MLE|极大似然",
    "信息系数": r"信息系数",
    "共线": r"共线",
    "测量误差 / 衰减": r"测量误差|衰减偏差|attenuation",
    "前视偏差": r"前视|look-ahead|偷看未来",
    "主成分 / PCA": r"主成分|PCA",
    "遗漏变量": r"遗漏变量",
    "偏差–方差": r"偏差–方差|偏差-方差|bias–variance|bias-variance",
}


def r1_pages():
    """按侧栏顺序返回 (题号, 目录名, 侧栏文字)。第 3 题有三个文件，题号从目录名对应。"""
    s = (ROOT / "_quarto.yml").read_text(encoding="utf-8")
    a = s.index('section: "Headlands · 第一轮"')
    b = s.index("\n      - section:", a + 10)
    out, seen = [], set()
    for m in re.finditer(r'href: problems/([^/]+)/[^\n]+\n\s+text: "([^"]+)"', s[a:b]):
        slug, text = m.group(1), m.group(2)
        if slug in seen or slug == "headlands-r1-summary":
            continue
        seen.add(slug)
        num = int(text.split(" · ")[0]) if " · " in text and text.split(" · ")[0].isdigit() else 3
        out.append((num, slug, text))
    return out


def page_text(slug):
    d = ROOT / "problems" / slug
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(d.glob("*.qmd")))


def concept_counts(pages=None):
    pages = pages or r1_pages()
    texts = {num: page_text(slug) for num, slug, _ in pages}
    rows = []
    for name, pat in CONCEPTS.items():
        rx = re.compile(pat)
        hits = sorted(num for num, t in texts.items() if rx.search(t))
        rows.append((name, len(hits), sum(len(rx.findall(t)) for t in texts.values()), hits))
    return sorted(rows, key=lambda r: (-r[1], -r[2]))


def concept_by_cluster(counts, top=12):
    """每个概念在每个主题里出现在几道题里。"""
    names = [r[0] for r in counts[:top]]
    M = []
    for name in names:
        hits = set(next(r[3] for r in counts if r[0] == name))
        M.append([len(hits & set(v)) for v in CLUSTERS.values()])
    return names, M
