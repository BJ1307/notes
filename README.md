# 面试题笔记

量化面试题的学习笔记：题干、推导、跑出来的数据、考场代码、追问。用 [Quarto](https://quarto.org) 生成静态网站，生成好的网页在 `docs/`。

## 目录

```
_quarto.yml            网站配置（侧边栏、主题）
index.qmd              首页
styles.css             样式
shared/plotstyle.py    全站统一的作图风格
problems/
  uniform-resampler/   第 1 题：均匀重采样
    index.qmd            主讲义
    followups.qmd        追问与实际用途
    engineering.qmd      代码与工程（C++、Python 运行机制、面试问答）
    faq.qmd              疑难问答与自测
    code/                可单独运行的完整代码
    tests/               检查讲义结论的测试
    results/             测速结果（和机器有关，不在生成网站时重跑）
  topo-sort/           第 2 题：依赖排序（index / followups / engineering，code/ tests/ results/）
  random-subspace/     第 3 题：随机子空间投影（index / followups / engineering，code/ tests/）
  lob-code-test/       第 4 题：订单簿 code test
  twap/                第 5 题：从匿名成交里识别 TWAP 母单（index / followups / engineering，code/ tests/ results/）
  portfolio-cash/      第 6 题：风险资产与现金（index，code/ tests/）
  two-assets/          第 7 题：两项风险资产（index，code/ tests/）
  autocorr-regression/ 第 8 题：自相关下的样本方差（index）与反向回归（reverse），code/ tests/
  interaction-attenuation/ 第 9 题：交互项、显著性、检验与衰减偏差（index，code/ tests/）
docs/                  生成好的网站（不要手改）
_freeze/               代码块的运行结果缓存（不要手改）
```

## 本地运行

```bash
pip install quarto-cli jupyter numpy scipy pandas matplotlib statsmodels scikit-learn pytest
quarto preview              # 本地预览，改完自动刷新
quarto render               # 生成到 docs/
pytest problems             # 跑所有测试
```

网站是黑底白字：主题在 `custom.scss`（基于 Bootswatch 的 darkly），图的配色在 `shared/plotstyle.py`。

画图用到中文字体 Noto Sans CJK SC；Linux 上装 `fonts-noto-cjk`，macOS 自带的苹方也可以（改 `shared/plotstyle.py` 里的字体名）。

## 上线

网站已经上线：<https://bj1307.github.io/notes/>（GitHub Pages，来源是 `main` 分支的 `/docs` 文件夹）。
改完讲义后运行 `quarto render`，把 `docs/` 和 `_freeze/` 一起提交推送，网站会在一两分钟内自动更新。
