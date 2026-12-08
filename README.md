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
  topo-sort/           第 2 题：依赖排序
  random-subspace/     第 3 题：随机子空间投影
  lob-code-test/       第 4 题：订单簿 code test
docs/                  生成好的网站（不要手改）
_freeze/               代码块的运行结果缓存（不要手改）
```

## 本地运行

```bash
pip install quarto-cli jupyter numpy matplotlib pytest
quarto preview              # 本地预览，改完自动刷新
quarto render               # 生成到 docs/
pytest problems             # 跑所有测试
```

画图用到中文字体 Noto Sans CJK SC；Linux 上装 `fonts-noto-cjk`，macOS 自带的苹方也可以（改 `shared/plotstyle.py` 里的字体名）。

## 上线

仓库设为公开（或者账号是 GitHub Pro），然后在 Settings → Pages 里把来源设为 `main` 分支的 `/docs` 文件夹。
