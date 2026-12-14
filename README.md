# 面试题笔记

量化面试题的学习笔记：题干、推导、跑出来的数据、考场代码、追问。用 [Quarto](https://quarto.org) 生成静态网站，生成好的网页在 `docs/`。

## 目录

```
_quarto.yml            网站配置（侧边栏、主题）
index.qmd              首页
styles.css             样式
tracker.html           访问提醒：有人打开页面时用 Bark 推送到手机（自己的设备访问一次 ?notrack 即可排除）
shared/plotstyle.py    全站统一的作图风格
shared/cpprun.py       测试里编译、运行 C++ 的小工具（g++ -std=c++17）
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
  lob-code-test/       第 4 题：订单簿 code test（index / eda / part1 C++ 重建 / part2 建模 / lasso Part 2 详解，code/ tests/）
  twap/                第 5 题：从匿名成交里识别 TWAP 母单（index / followups / engineering，code/ tests/ results/）
  portfolio-cash/      第 6 题：风险资产与现金（index，code/ tests/）
  two-assets/          第 7 题：两项风险资产（index，code/ tests/；mv_linalg 是第 6、7 题的线性代数写法）
  autocorr-regression/ 第 8 题：自相关下的样本方差（index）与反向回归（reverse），code/ tests/
  interaction-attenuation/ 第 9 题：交互项、显著性、检验与衰减偏差（index，code/ tests/）
  islands/             第 10 题：岛屿与飞地（index；code/ 里 Python 金标准和 C++，tests/ results/）
  dice-game/           第 11 题：骰子游戏（同上）
  is-square/           第 12 题：判断 4 个点是否构成正方形（同上）
  swap-square/         第 13 题：交换一对数字后恢复 a² = b（同上）
  subjective-code-alpha/ 第 14 题：主观题（好代码、代码库变大、判断别人的 alpha）
  param-change-backtest/ 第 15 题：改一个参数回测变好了，是真的还是噪声（index，code/ tests/）
  optimal-trade-size/  第 16 题：15 分钟 alpha 该交易多少（index，code/ tests/）
  subjective-trading-python/ 第 17 题：主观题（交易 vs AI；想改 Python 和 C++ 的什么），code/ tests/
  count-inversions/    第 18 题：数逆序对（index，code/ tests/）
  sliding-variance/    第 19 题：最近 k 个数的方差（index，code/ tests/）
  lost-boarding-pass/  第 20 题：丢了登机牌的乘客（index，code/ tests/）
  volume-alpha/        第 21 题：用成交量构造 alpha 信号（index，code/ tests/）
  twitter-signal/      第 22 题：把推特帖子变成收益信号（index，code/ tests/）
  market-industry-beta/ 第 23 题：估计市场 beta 和行业 beta（index，code/ tests/）
  r2-vs-profit/        第 24 题：为什么 R² 更高的模型赚得更少（index，code/ tests/）
  validate-predictor/  第 25 题：在 500 只股票上验证日频信号要多少数据（index，code/ tests/）
  pvalue-sample-size/  第 26 题：p 值相同、样本量不同，哪个证据更强（index，code/ tests/）
  ridge-via-ols/       第 27 题：只有 OLS 求解器，怎么做岭回归（index，code/ tests/）
  car-groups/          第 28 题：单车道车队数的期望（index，code/ tests/）
  flight-occupancy/    第 29 题：随机乘客看到的上座率（index，code/ tests/）
  max-sharpe-two/      第 30 题：两个已知 Sharpe 的资产，组合的最大 Sharpe（index，code/ tests/）
  ooo-kv-store/        第 31 题：乱序消息同步的键值表（index，code/ tests/）
  tick-ladder/         第 32 题：可配置的价格阶梯（index，code/ tests/）
  machine-allocation-debug/ 第 33 题：C++ 调试题，任务分配给最少的机器（index，code/ tests/）
  abc-subsequences/    第 34 题：数 "abc" 子序列（index，code/ tests/）
  ridge-relative-change/ 第 35 题：岭回归系数相对 OLS 的变化（index，code/ tests/）
  ridge-penalty-constraint/ 第 36 题：岭回归的惩罚形式与约束形式（index，code/ tests/）
  added-predictor-corr/ 第 37 题：加入自变量后旧拟合值与拟合值变化的相关系数（index，code/ tests/）
  pooled-r2-bounds/    第 38 题：四组合并后 R² 的上下界（index，code/ tests/）
  coin-100-tail/       第 39 题：100 枚硬币多于 60 个正面的概率（index，code/ tests/）
  coefficient-sign-flip/ 第 40 题：加入 X2 后 X1 的系数变号（index，code/ tests/）
  open-tank-min-area/   第 41 题：体积为 1 的无盖鱼缸，表面积最小（index，code/ tests/）
  median-two-sorted/    第 42 题：两个有序数组合并后的中位数（index，code/ tests/）
  backtest-vs-live/     第 43 题：回测好、实盘不赚钱的原因与排查（index，code/ tests/）
  hft-vs-mft/           第 44 题：夏普相同的 HFT 与 MFT 怎么分配、怎么选（index，code/ tests/）
  regression-confidence/ 第 45 题：回归的 confidence 指标与样本量（index，code/ tests/）
  rolling-std-plot/     第 46 题：滚动训练时目标与预测的标准差（index，code/ tests/）
  fibonacci-paths/      第 47 题：有向图里的 Fibonacci 路径计数（index，code/ tests/）
  matrix-chain-abx/     第 48 题：优化 A @ B @ X（index，code/ tests/）
  matrix-power-vector/  第 49 题：优化 A^k @ x（index，code/ tests/）
  sum-matrix-product/   第 50 题：优化 A @ B 所有元素之和（index，code/ tests/）
  pairwise-sq-dist/     第 51 题：所有样本对的平方距离之和（index，code/ tests/）
  list-vs-tuple/        第 52 题：list 和 tuple 的区别；tuple 何时可变（index，code/ tests/）
  generator-vs-list/    第 53 题：generator 和 list 的区别（index，code/ tests/）
  ols-assumptions/      第 54 题：OLS 的假设（index，code/ tests/）
  ab-test-proportions/  第 55 题：A/B 测试，p_A = p_B 吗（index，code/ tests/）
  winrate-ci/           第 56 题：胜率 ±2% 的置信区间要多少笔交易（index，code/ tests/）
  pvalue-definition/    第 57 题：什么是 p 值（index，code/ tests/）
  ols-basics/           第 58 题：OLS 两句话与损失函数（index，code/ tests/）
  regularization/       第 59 题：正则化；Ridge 对 OLS、Lasso 对 Ridge（index，code/ tests/）
  feed-delay-500ms/     第 60 题：行情固定 500ms 延迟怎么办（index，code/ tests/）
  convince-improvement/ 第 61 题：怎么说服同事改进有效（index，code/ tests/）
  trading-system-design/第 62 题：自动交易系统怎么拆（index，code/ tests/）
  cpp-vs-python/        第 63 题：C++ 和 Python 的区别（index，code/ tests/）
  cpp-smart-pointers/   第 64 题：C++ 智能指针（index，code/ tests/）
  top-k-notional/       第 65 题：按成交额取 top K（ticker 取最大）（index，code/ tests/）
  order-queue-position/ 第 66 题：订单队列 Put/Delete/Modify/Query（index，code/ tests/）
  memory-pool/          第 67 题：用户态固定大小内存池（index，code/ tests/）
  lockfree-design/      第 68 题：无锁数据结构设计（index，code/ tests/）
  stack-increment/      第 69 题：LeetCode 1381 带增量操作的栈（index，code/ tests/）
  stock-buy-sell/       第 70 题：LeetCode 121/122 买卖股票（index，code/ tests/）
  house-robber/         第 71 题：LeetCode 198 打家劫舍（index，code/ tests/）
  merge-intervals/      第 72 题：LeetCode 56 合并区间（index，code/ tests/）
  model-evaluation/     第 73 题：怎么判断假设好不好；R² 的问题（index，code/ tests/）
  beyond-linear-regression/ 第 74 题：线性回归之外的回归模型（index，code/ tests/）
  sample-from-data/     第 75 题：按一组数的分布随机生成（index，code/ tests/）
  microstructure-signals/第 76 题：微观结构信号；单资产订单数据（index，code/ tests/）
  orthogonal-regression/第 77 题：OLS 的依据；何时用垂直距离（index，code/ tests/）
  selection-correlation/第 78 题：只看大学生时 IQ 与 EQ 的相关（index，code/ tests/）
  categorical-clustering/第 79 题：类别特征的聚类（index，code/ tests/）
  asof-join/            第 80 题：C++ as-of join（index，code/ tests/）
  cpp17-constructors/   第 81 题：C++17 与构造函数（index，code/ tests/）
  oop-event-filter/     第 83 题：OOP 事件过滤器（index，code/ tests/）
  ticker-hash/          第 84 题：ticker 变成 64 位整数（index，code/ tests/）
  multi-frequency-features/ 第 85 题：不同频率特征合并（index，code/ tests/）
  new-feature-short-history/ 第 86 题：历史很短的新特征（index，code/ tests/）
  mutable-default-arg/  第 87 题：Python 可变默认参数（index，code/ tests/）
  significance-power/   第 88 题：显著性和检验力（index，code/ tests/）
  tail-recursion/       第 89 题：尾递归（index，code/ tests/）
  josephus/             第 90 题：约瑟夫环 F(N, k)（index，code/ tests/）
  regression-h0-mle/    第 91 题：回归的原假设、α 和 MLE（index，code/ tests/）
  negative-r2/          第 92 题：R² 能否为负（index，code/ tests/）
  hedge-ratio/          第 93 题：对冲比例与 β 之积（index，code/ tests/）
  robust-hyperparameter/第 94 题：稳健的超参数选择（index，code/ tests/）
  feature-inclusion-test/第 95 题：加特征的检验与模型比较（index，code/ tests/）
  variable-screening/   第 96 题：变量筛选、PCA 和正则化选择（index，code/ tests/）
  arima-assumptions/    第 97 题：ARIMA 的假设（index，code/ tests/）
  overfitting-backtest/ 第 98 题：过拟合和时间序列回测（index，code/ tests/）
  take-or-regenerate/   第 99 题：抽数游戏（最优停止）（index，code/ tests/）
  feature-selection-10k/第 100 题：10,000 个特征选 30 个（index，code/ tests/）
  headlands-r1-summary/ Headlands 第一轮总结页：主题分类、高频概念统计、优先级、对照表（index，code/ tests/）
  parimutuel-read/      第 101 题：奖池市场怎么读、押哪边（index，code/ tests/）
  parimutuel-bet-size/  第 102 题：押 1 美元赚、押 5 美元亏；池子深度（index，code/ tests/）
  parimutuel-optimal-bet/第 103 题：最优下注额；我加钱和你加钱（index，code/ tests/）
  parimutuel-two-markets/第 104 题：两个奖池的套利与金额（index，code/ tests/）
  optiver-tpu/          第 105 题：Optiver TPU 笔试，拆成 18 页（index、01–17；code/project 是项目原文件，code/derived 是从模拟器导出的小数据，code/figs.py 画全部图，tests/）
  optiver-oa/           Optiver OA 总览页（全部答案）
  oa-sum-mult6/         第 230 题：累计点数第一次是 6 的倍数：平均掷几次（index + 原题照片）
  oa-two-dice-3or10/    第 231 题：两枚骰子的和是 3 或 10（index + 原题照片）
  oa-four-dice-odd/     第 232 题：四枚骰子的和是奇数（index + 原题照片）
  oa-coins-boxes/       第 233 题：61 枚硬币放进 15 个盒子：一定有盒子多于 4 枚（index + 原题照片）
  oa-dice-product-prime/ 第 234 题：两枚骰子的乘积是质数（index + 原题照片）
  oa-double-half-stock/ 第 235 题：股价翻倍或减半：持有 5 次的期望利润（index + 原题照片）
  oa-stock-return-100/  第 236 题：10 天后股价恰好回到 100（index + 原题照片）
  oa-biased-doubles/    第 237 题：有偏骰子掷出对子（index + 原题照片）
  oa-normal-top2/       第 238 题：10 个标准正态数里最大的两个相乘（index + 原题照片）
  oa-darts-square/      第 239 题：正方形上的两支飞镖距离在 10 厘米以内（index + 原题照片）
  oa-martingale-63/     第 240 题：63 美元的加倍下注法：期望利润（index + 原题照片）
  oa-overshoot-100/     第 241 题：累计点数越过 100：最后一次是 2 的概率（index + 原题照片）
  oa-girls-exceed/      第 242 题：生到女孩比男孩多为止：期望孩子数是无穷大（index + 原题照片）
  oa-face-sums-100/     第 243 题：按点数分栏累计，某一栏超过 100 就停：偶数点出现几次（index + 原题照片）
  oa-square-in-5/       第 244 题：最多掷 5 次，累计和碰到平方数就赢 1 美元（index + 原题照片）
  oa-dice-beat-friend/  第 249 题：两人各掷一枚骰子：你的点数严格更大（index + 原题照片）
  oa-perfect-powers/    第 250 题：一百万以下有多少个完全幂（index + 原题照片）
  oa-score-percentile/  第 251 题：200 个成绩里高亮的 80 分在第几百分位（index + 原题照片）
  oa-seq-quadratic/     第 252 题：时间序列 34、73、144、253、400、577 的下一项（index + 原题照片）
  oa-path-length/       第 253 题：直角折线路径的总长度（比例尺题）（index + 原题照片）
  oa-acute-stick/       第 254 题：随机折两次的木棍组成锐角三角形（index + 原题照片）
  oa-more-heads/        第 255 题：两人各抛两枚硬币：你的正面严格更多（index + 原题照片）
  oa-first-one-wins/    第 256 题：轮流掷骰子，先掷出 1 的人赢；朋友先手（index + 原题照片）
  oa-marble-product/    第 257 题：1 到 6 号球里取三个，号码乘积的期望（index + 原题照片）
  oa-shapes-draw/       第 258 题：不放回抽两个图形，得到一个正方形和一个圆（index + 原题照片）
  oa-seq-growth/        第 259 题：时间序列 2、5、10、26、75、206 的下一项（index + 原题照片）
  oa-number-rows/       第 260 题：只拍到两行数字的残图（按“求和”读法）（index + 原题照片）
  oa-two-inputs/        第 261 题：两个输入预测输出：系数 0.43 和 −1.15（index + 原题照片）
  oa-third-gap/         第 262 题：20 个数里第三大减第三小（index + 原题照片）
  oa-dice-pips/         第 263 题：100 枚骰子里只数 1 和 6 的点数之和（index + 原题照片）
  oa-uneven-coupons/    第 264 题：100 种券、第 i 种概率 i/5050：集齐平均要几张（index + 原题照片）
  oa-coin-heads/        第 265 题：图中硬币正面朝上的百分比（index + 原题照片）
  oa-needle-two-lines/  第 266 题：长 3/4 的针恰好穿过两条平行线（index + 原题照片）
  oa-sprint-rank/       第 267 题：百米赛跑：B 赢、B 赢超过半秒、A 跑进 10 秒（index + 原题照片）
  oa-ball-height/       第 268 题：预测球在 3.25 秒的高度：三种加权平均（index + 原题照片）
  oa-football-missing/  第 269 题：循环赛缺 A 对 B：A 输、打平、B 至少进 4 球（index + 原题照片）
  oa-insurance-models/  第 270 题：车价和保险理赔：两条回归线的预测差和大额理赔（index + 原题照片）
  oa-free-throw/        第 271 题：罚球 100 投 50 中，到 200 次时的命中率（index + 原题照片）
  oa-particles-walk/    第 272 题：两个粒子随机游走 100 秒：离开第一象限、越过 y = 10（index + 原题照片）
  oa-populations/       第 273 题：三个种群：20 天后谁最多、A 和谁相交更多次（index + 原题照片）
  oa-test-six/          第 274 题：十名学生的第六次考试：谁比谁高、有没有人恰好 90 分（index + 原题照片）
  oa-two-classes/       第 275 题：两个班的成绩分布：低于 60、条件比较、谁更高（index + 原题照片）
  oa-four-funds/        第 276 题：四只基金十年收益：明年谁跑赢、十年累计谁更高（index + 原题照片）
  oa-signal-graph/      第 277 题：信号在有向图上走 100 步：在 B、D、F 的概率（index + 原题照片）
  oa-house-missing/     第 278 题：房屋表的缺失值：A > 1000、F > 1400、D > 10（index + 原题照片）
  oa-biased-dice-rank/  第 279 题：三枚可能有偏的骰子：D₁ + D₂ > 2D₃ 等三个不等式（index + 原题照片）
  oa-scatter-predict/   第 280 题：从散点图预测 Y：两个版本的三件事（index + 原题照片）
  oa-linear-combo/      第 281 题：B 是 A 和 C 的线性组合：A − 0.5C、3A − 2C、2A − C（index + 原题照片）
  oa-car-brands/        第 282 题：二手车的年份、品牌和价格：三种条件概率（index + 原题照片）
  oa-cards-after-10/    第 283 题：52 张牌扔掉前 10 张，下一张是红牌（index + 原题照片）
  oa-three-smallest-3/  第 284 题：掷四枚骰子，最小的三个点数之和是 3（index + 原题照片）
  oa-two-dice-7/        第 285 题：两枚骰子的和是 7（index + 原题照片）
  oa-gamblers-ruin/     第 286 题：60% 正面的硬币，从 10 美元押到 20 美元（index + 原题照片）
  oa-grid-meet/         第 287 题：4 × 4 网格上相向随机走：A 和 B 不相遇（index + 原题照片）
  oa-dice-diff-gt2/     第 288 题：两枚骰子的点数差大于 2（index + 原题照片）
  oa-three-2digit-sum/  第 289 题：三个随机两位数之和是三位数（index + 原题照片）
  oa-roll-until-gt4/    第 290 题：一直掷骰子直到掷出大于 4：所有点数之和的期望（index + 原题照片）
  oa-ones-gt-tens/      第 291 题：随机两位数的个位大于十位（index + 原题照片）
  oa-three-card-product/ 第 292 题：从 52 张牌里抽三张，点数乘积的期望（index + 原题照片）
  oa-3digit-difference/ 第 293 题：两个随机三位数之差是两位数（index + 原题照片）
  oa-distinct-sum10/    第 294 题：从 1 到 9 里取两个不同的数，和至少为 10（index + 原题照片）
  oa-coin-runs-three/   第 295 题：抛 8 枚硬币，出现连续三个相同（index + 原题照片）
  oa-dice-walk-10/      第 296 题：骰子决定左右走：平均几次离原点 10 步（index + 原题照片）
  oa-coin-pairs-100/    第 297 题：100 枚硬币去掉一正一反的配对，剩下的归你（index + 原题照片）
  oa-octagon-meet/      第 303 题：八边形对顶的两个粒子：平均抛几枚硬币才相遇（index + 原题照片）
  oa-three-cards-nondecreasing/ 第 304 题：抽三张牌，点数按不降的顺序出现（index + 原题照片）
  oa-thirteen-no-ace/   第 305 题：抽 13 张牌一张 A 都没有（index + 原题照片）
  oa-dice-subset-five/  第 306 题：三枚骰子里取若干个加起来等于 5（index + 原题照片）
  oa-grid-center-exit/  第 307 题：10 × 10 网格中心的随机游走：平均几步碰到边界（index + 原题照片）
  oa-three-colors-remaining/ 第 308 题：红黄蓝各 10 个球，抽到只剩两种颜色时还剩几个（index + 原题照片）
  oa-ten-rolls-bankrupt/ 第 309 题：10 美元掷 10 次骰子，偶数加 1、奇数减 1：破产的概率（index + 原题照片）
  oa-six-dice-three-same/ 第 310 题：六枚骰子里至少三个点数相同（index + 原题照片）
  oa-roll-until-repeat/ 第 311 题：一直掷骰子直到连续两次相同：掷几次、乘积和总和（index + 原题照片）
  oa-three-colors-first-three/ 第 312 题：红黄蓝各 10 个球，前三个颜色都不同（index + 原题照片）
  oa-face-counts-100/   第 313 题：记每种点数出现的次数，某一种超过 100 就停：点数总和的期望（index + 原题照片）
  oa-decagon-opposite/  第 314 题：十边形上的懒惰随机游走：走到最远顶点的平均时间（index + 原题照片）
  oa-cards-gap-two/     第 315 题：三张牌的点数两两相差至少 2（index + 原题照片）
  oa-contains-seven/    第 316 题：1 到 1,000,000 里随机一个数，含有数字 7（index + 原题照片）
  oa-thirty-plus-minus/ 第 317 题：从 30 开始，10 次各一半机会加 1 或减 1：最终分数的期望（index + 原题照片）
  oa-six-coins-at-most3/ 第 318 题：抛 6 枚硬币，至多 3 个正面（index + 原题照片）
  oa-hexagon-return/    第 319 题：六边形上的随机游走：平均多久回到起点（index + 原题照片）
  oa-d10-sums-equal/    第 320 题：两人各掷两次十面骰求和，两个和相等（index + 原题照片）
  oa-six-coins-more-heads/ 第 321 题：抛 6 枚硬币，正面多于反面（index + 原题照片）
  oa-fruit-trading-game/ 第 322 题：终面技术轮：两队投水果，交易“橙子总数 × 柠檬总数”（index + 原题照片）
  d9-hedge-reroll/      第 106 题：d9 做市、对冲与重掷（index，code/ tests/）
  zany-dice/            第 107 题：Zany dice 多臂老虎机（index，code/ tests/）
  js-onsite-summary/    Jane Street onsite 总结页：四道题的策略、共同工具、易错点、要记住的数字（index）
  sports-analysts/      第 108 题：体育预测，10 个分析师、没有日期（index，code/ tests/）
  monopoly-doubling/    第 109 题：Monopoly 加倍（加倍方块）（index，code/ tests/）
  chip-portfolio/       第 110 题：筹码投资组合（index，code/ cpp/ tests/）
  spaceship-cargo/      第 111 题：太空飞船运货，三页（index 幸存者分析、deploy 试发与配置、exam 考场操作清单；code/data 是缓存的网格结果，cpp/ tests/）
  grid-game-mm/         第 112 题：3×3 递增格子游戏做市（index 纸笔估值，variants 另一份面经的追问，code/ cpp/ tests/；code/data 是 C++ 精确核对的缓存结果）
  online-selling/       第 113 题：在线销售，门槛 DP 与相关报价（index，code/ 含 C++，tests/）
  card-draft/           第 114 题：抽 3 留 1 的卡牌游戏与做市，两页（index 中文版技能卡；english 英文版赛前选奖励卡，84 种选法的精确动态规划；code/ 含 C++ 和缓存的模拟结果，tests/）
  raffle/               第 115 题：Excel 抽奖，买票数和会反应的玩家（index，code/ 含 C++，tests/）
  dice-search/          第 116 题：10 个骰子找 60，指数策略（index，code/ 含 C++ 和缓存的模拟结果 sim.npz，tests/）
  coin-hedge-borrow/    第 117 题：硬币上的两个赌注，对冲和借钱（index，code/ 含 C++，tests/）
  dice-mm-locked-deck/  第 118 题：骰子做市和锁住的筹码，特殊筹码的期权价值（index，code/ 含动态规划和缓存结果，cpp/，tests/）
  colour-die-product/   第 119 题：三色骰子乘积做市，强制成交时引导方向（index，code/，cpp/，tests/）
  snakes-ladders-mm/    第 120 题：蛇梯棋做市，随机机器人与知情机器人（index 第一页，product 两个骰子的乘积，code/ 含缓存的模拟结果，cpp/，tests/）
  worldcup-mm/          第 121 题：世界杯做市（index 推导，dialogue 逐问对话，code/ 含 C++，tests/）
  card-mm-basic/        第 122 题：基础做市，骰子和四张牌的五个合约（index 推导，dialogue 逐问对话，code/ 含 C++，tests/）
  croissant-bakery/     第 123 题：面包店可颂 notebook 题，重构的模拟器、实验设计和报童问题（index，code/ 含模拟器和缓存结果，cpp/，tests/）
  coin-bandit-mm/       第 129 题：硬币选择游戏，换币门槛与为真实概率做市（index，code/ 含 C++，tests/）
  card-differences/     第 130 题：13 张暗牌比差值、翻转不可分辨、为游戏做市（index，code/ 含 C++，tests/）
  basketball-bots/      第 131 题：投球比赛，为赢倒推（index，code/ 含 C++，tests/）
  online-sorting/       第 132 题：n 个空格放 U(0,1) 的数、递增才赢（index，code/ 含 C++，tests/）
  keyboard-words/       第 133 题：随机打字数单词（index 期望和条件期望，trading 做市和下注，code/ 含 C++，tests/）
  roulette-bonus/       第 134 题：轮盘奖金的流水要求（index，code/ 含 C++，tests/）
  guess-number/         第 140 题：有代价的猜数（index，code/ 含 C++，tests/）
  five-person-app/      第 141 题：五人 app 公平抽人（index，code/ 含 C++，tests/）
  toy-cancel/           第 146 题：玩具成对抵消（index，code/ 含 C++，tests/）
  three-card-mm/        第 147 题：三人抽牌做市（index，code/ 含 C++，tests/）
  concert-lottery/      第 161 题：演唱会抽票和订阅（index，code/，tests/）
  baccarat-natural/     第 162 题：百家乐天牌和平局赔率（index，code/，tests/）
  cart-rows/            第 163 题：两排购物车（index，code/，tests/）
  uniform-sum-quarter/  第 164 题：均匀数之和不超过 N/4（index，code/，tests/）
  dice-rounds/          第 165 题：两轮掷骰子比大小（index，code/，tests/）
  color-runs/           第 166 题：红黑牌轮流拿同色（index，code/，tests/）
  conclave-vote/        第 167 题：教皇选举（index，code/，tests/）
  gauss-disk/           第 168 题：两个正态的平方和（index，code/，tests/）
  two-children-odds/    第 169 题：两孩家庭和公平赔率（index，code/，tests/）
  secretary-rank/       第 170 题：秘书问题和按名次付钱（index，code/，tests/）
  rps-elimination/      第 171 题：多人石头剪刀布淘汰赛（index，code/，tests/）
  sandwich-split/       第 172 题：三明治平分、每块大于 1/n（index，code/，tests/）
  coin-replay/          第 173 题：每个正面 5 美元、可以重玩（index，code/，tests/）
  poison-wine/          第 174 题：毒酒和 10 只老鼠（index，code/，tests/）
  cover-time/           第 175 题：随机游走的覆盖时间（index，code/，tests/）
  bet-fold-poker/       第 176 题：[0, 1] 下注—弃牌扑克（index，code/，tests/）
  bold-play-casino/     第 177 题：百家乐和轮盘的大胆下注（index，code/ 含 C，tests/）
  robot-products/       第 186 题：机器人和产品（index，code/，tests/）
  squared-die/          第 187 题：平方分骰子、掷到 6 清零（index，code/，tests/）
  coin-recreate/        第 188 题：重现抛硬币序列（index，code/，tests/）
  normal-generation/    第 189 题：用均匀数生成正态（index，code/，tests/）
  ant-stairs/           第 190 题：蚂蚁爬台阶（index，code/，tests/）
  die-reroll-cost/      第 191 题：付费重掷 n 面骰子（index，code/，tests/）
  even-rolls/           第 192 题：掷到 1 成功的串长（index，code/，tests/）
  black-paths/          第 193 题：格子里的黑色特殊线（index，code/，tests/）
  card-rps/             第 124 题：购买卡牌与石头剪刀布，规则重构、第二阶段极小极大和第一阶段动态规划（index，code/ 含 C++，tests/）
  queue-switch/         第 125 题：100 人换队及三个追问的均衡（index，code/ 含 C++ 和模拟，tests/）
  red-blue-stop/        第 126 题：红蓝翻牌的最优停止，三种红牌规则（index，code/ 含 C++，tests/）
  hourglass-egg/        第 127 题：4 和 7 分钟沙漏煮 9 分钟的蛋（index，code/ 含 C++，tests/）
  six-buttons/          第 128 题：六个按钮两轮决策，只看总收益时的试探（index，code/ 含 C++，tests/）
  balls-boxes/          第 135 题：两个盒子随机放球、取球，随机游走上界和四个追问（index，code/ 含 C++，tests/）
  sealed-bid-binomial/  第 136 题：随机奖品的密封报价、对手分布和承诺（index，code/ 含 C++ 和线性规划，tests/）
  dice-wallet-auction/  第 137 题：两颗骰子的加价拍卖（钱包游戏）（index，code/ 含 C++，tests/）
  square-bust/          第 138 题：掷到平方数就出局的最优停止，单调和不单调（index，code/ 含 C++，tests/）
  mice-cheese/          第 139 题：老鼠和奶酪的资源分配（index，code/ 含 C++，tests/）
  tower-destroy/        第 142 题：建塔、招募、摧毁的逆向分析和一般规则（index，code/ 含 C++，tests/）
  seat-claim/           第 143 题：五人轮流领钱、抢 1 号位的稳定策略（index，code/ 含 C++，tests/）
  hundred-cards/        第 144 题：一百张空白卡片的极小化极大写法（index，code/ 含 C++，tests/）
  reroll-dice/          第 145 题：两人掷骰子可重掷一次的均衡和黄金分割阈值（index，code/ 含 C++，tests/）
  elevator-stops/       第 148 题：电梯到你家之前平均停几次（index，code/ 含 C++，tests/）
  chocolate-grid/       第 149 题：巧克力网格随机吃掉几块会不会断开（index，code/ 含 C++，tests/）
  number-tokens/        第 150 题：三人轮流选数分代币（index，code/ 含 C++，tests/）
  rps-coin/             第 151 题：带硬币的石头剪刀布的价值（index，code/ 含 C++ 和线性规划，tests/）
  marble-blue/          第 152 题：99 绿 1 红摸球的最优停止和翻倍蓝球（index，code/ 含 C++，tests/）
  three-boxes/          第 153 题：三个盒子扔球，空盒 +1 有球 −1（index，code/ 含 C++，tests/）
  roll-until-four/      第 154 题：掷到 4 为止的最大点数期望（index，code/ 含 C++，tests/）
  cereal-toys/          第 155 题：麦片盒玩具，7 盒平均集到几种（index，code/ 含 C++，tests/）
  minus-ten-game/       第 156 题：1 到 100 选数、大的减 10 再比（index，code/ 含 C++ 和线性规划，tests/）
  bakery-cakes/         第 157 题：面包店烤蛋糕的批量和期望成本（index，code/ 含 C++ 动态规划，tests/）
  unknown-coin/         第 158 题：不知道偏差的硬币猜 100 次（index，code/ 含 C++，tests/）
  first-to-four/        第 159 题：先到 4 次，打满 7 次的概率（index，code/ 含 C++，tests/）
  painted-die/          第 160 题：在空白骰子上画点，正好加到 10（index，code/ 含 C++，tests/）
  coin-coupons/         第 178 题：五枚硬币和重抛券：券放哪、值多少（index，code/ 含 C++，tests/）
  tournament-volunteer/ 第 179 题：45 人五轮锦标赛：要不要报名上场（index，code/ 含 C++，tests/）
  greenbook-dice/       第 180 题：绿皮书掷骰子：大于几继续掷（倒推）（index，code/ 含 C++，tests/）
  slot-machines/        第 181 题：20 台老虎机：每台试几次再换（index，code/ 含 C++，tests/）
  claim-deck/           第 182 题：1 到 5 的牌堆：对手 claim 付钱，怎样组牌（index，code/ 含 C++，tests/）
  knight-4x4/           第 183 题：4×4 棋盘上的马：能不能走遍每格（index，code/ 含 C++，tests/）
  connect-k-coding/     第 184 题：上半平面从底部插入的连 k 子（coding）（index，code/ 含 C++，tests/）
  coprime-game/         第 185 题：2 到 30 轮流说互质的数：先手还是后手（index，code/ 含 C++，tests/）
  dice-square-median/   第 194 题：一颗骰子的平方、两颗之积、中位数的平方：选哪个（index，code/ 含 C++，tests/）
  shrinking-die/        第 195 题：面数递减的骰子：100、80、60、40、20 面（index，code/ 含 C++，tests/）
  path-race/            第 196 题：两人掷骰子沿 1000 个点抢钱：6 面还是 10 面（index，code/ 含 C++，tests/）
  two-bus-stops/        第 197 题：两个公交站：看到车开走后去哪个站等（index，code/ 含 C++，tests/）
  median-three-uniform/ 第 198 题：三个 [0, 3] 均匀数的中位数落在 [1, 2]（index，code/ 含 C++，tests/）
  sign-flip-normal/     第 199 题：Y = XZβ + e：随机翻号后还是正态吗（index，code/ 含 C++，tests/）
  good-bad-stop/        第 207 题：好球坏球随时停手：3 好 2 坏、26 红 26 黑（index，code/ 含 C++，tests/）
  cake-flavor/          第 208 题：吃蛋糕判断口味：吃几个、看到什么就停（index，code/ 含 C++，tests/）
  sock-drawers/         第 209 题：三个抽屉里的三双袜子（index，code/ 含 C++，tests/）
  gift-steal/           第 210 题：三人抢礼物：玩家 2 看到多少就抢（index，code/ 含 C++，tests/）
  noodle-loops/         第 211 题：50 根面条随机打结：平均几个圈（index，code/ 含 C++，tests/）
  circle-pass/          第 212 题：100 人围圈传牌：几个人手里没牌（index，code/ 含 C++，tests/）
  monotone-six/         第 213 题：六个球组成单调序列：赢 150 输 1（index，code/ 含 C++，tests/）
  image-q1/             图片题1：Round 1 五枚硬币和重抛券（原图，重复第 178 题）（index，原图）
  image-q2/             图片题2：Round 2 45 人锦标赛报名（原图，重复第 179 题）（index，原图）
  traffic-light/        第 222 题：转过街角看到红灯还是绿灯：想少停车、想少等待（index，code/ 含 C++，tests/）
  table-legs/           第 223 题：随机装三条腿的圆桌：不倒的概率（index，code/ 含 C++，tests/）
  lemons-car/           第 224 题：二手车成交价：监管者定价，为什么谈不成（index，code/ 含 C++，tests/）
  paid-redraw/          第 225 题：花钱重来三题：宝箱、老虎机、工作报价（index，code/ 含 C++，tests/）
  highest-pays/         第 226 题：报数最高的人付钱：一个随机对手、再加一个理性对手（index，code/ 含 C++，tests/）
  box-choosing/         第 227 题：多人选箱子：撞车就抽签，四种规则下怎么选（index，code/ 含 C++，tests/）
  build-race/           第 228 题：盖楼、招人还是拆楼：同时出手，25 层对 40 层（index，code/ 含 C++，tests/）
  painting-option/      第 229 题：买画前的验货权：看一眼值多少钱，转卖能不能多赚（index，code/ 含 C++，tests/）
  three-dice-sum/       第 200 题：一颗和三颗骰子：标准差 1.71、2.96，至少 15 是 20/216（index，code/，tests/）
  min-two-dice/         第 201 题：100 面骰和 25 面骰取较小：11.96（index，code/，tests/）
  dice-sum-market/      第 202 题：三颗骰子之和做市：Kelly、看到 4 以后（index，code/，tests/）
  kelly-binary/         第 203 题：55% 一赔一：Kelly 10%；固定押 50 十局后 137（index，code/，tests/）
  digits-market/        第 204 题：给 9^999 的位数做市：954 位（index，code/，tests/）
  mislabeled-boxes/     第 205 题：三个标签全错的盒子：摸贴“一红一黄”的（index，code/，tests/）
  flow-behavioral/      第 206 题：行为题：市场事件、公司业务、为什么做交易（index）
  dice-distinct-faces/  第 214 题：骰子掷 10 次，平均几种点数：5.03（index，code/，tests/）
  dice-nondecreasing/   第 215 题：骰子掷 10 次不降：C(15, 5)/6¹⁰（index，code/，tests/）
  ols-vector-ridge/     第 216 题：OLS 向量形式、MLE 假设、共线性与岭回归；各假设保证什么、VIF（index，code/，tests/）
  r2-reverse-pca/       第 217 题：R²、y 对 x 与 x 对 y、旋转与主成分；PCA 怎么实现（index，code/，tests/）
  fibonacci-log-n/      第 218 题：第 n 个 Fibonacci 数：O(log n)；朴素递归的上下界（index，code/，tests/）
  dice-reroll-k/        第 219 题：重掷一次 4.25；掷过 1、2、3 无关；无限次 6（index，code/，tests/）
  equal-correlation/    第 220 题：两两等相关：ρ ≥ −1/(n − 1)（index，code/，tests/）
  permutations-dup/     第 221 题：全排列：回溯 O(n · n!)，有重复按值分支（index，code/，tests/）
  rw-abs-correlation/   第 245 题：二维随机游走：|X|、|Y| 的相关系数（index，code/，tests/）
  coin-pattern-wait/    第 246 题：HH 与 HT；长度 3 的模式的等待、10 次里的次数与方差（index，code/，tests/）
  pattern-overlap-gamble/第 247 题：重叠公式：赌徒论证（index，code/，tests/）
  pattern-reverse-tail/ 第 248 题：反转模式同分布；尾部求和公式（index，code/，tests/）
  adjacent-color-changes/ 第 298 题：相邻异色对的期望；模拟与显著性（index，code/，tests/）
  two-halfspace-events/ 第 299 题：X + Y > 0 且 X + 2Y > 0 的概率（index，code/，tests/）
  xtx-rank-condition/  第 300 题：XᵀX 的秩、OLS、岭与 Lasso、条件数；Lasso 写成 QP（index，code/，tests/）
  negative-r2-debug/   第 301 题：测试集 R² 很负怎么排查（index，code/，tests/）
  smallest-missing-positive/ 第 302 题：有序含重复数组的最小缺失正整数（index，code/，tests/）
  sparse-dot-product/  第 323 题：稀疏向量的内积、哈希表、完美哈希与生日问题（index，code/，tests/）
  ridge-lambda-scaling/ 第 324 题：岭回归的 λ 随维度、期限、尺度怎么变；不泄漏的交叉验证（index，code/，tests/）
  convex-blackbox/     第 325 题：黑箱凸函数求最小值（index，code/，tests/）
  analyst-target-signal/ 第 326 题：分析师目标价面板数据做买卖决定（index，code/，tests/）
  residual-connections/ 第 327 题：残差连接为什么有效（index，code/，tests/）
  lasso-select-refit/  第 328 题：高相关数据上诊断共线性、Lasso 选变量、重新拟合（index，code/，tests/）
  segment-intersection/ 第 329 题：两条线段是否相交（index，code/，tests/）
  egg-drop/ 第 342 题：扔鸡蛋：1 个、2 个、无限个蛋；k 个蛋的一般情形（index，code/，tests/）
  cnn-basics/ 第 343 题：卷积神经网络：卷积层、权重共享、感受野、反向传播（index，code/，tests/）
  monte-carlo-pi/ 第 344 题：随机点估计 π：均值、标准差、要多少点、减小方差（index，code/，tests/）
  chocolate-nim/ 第 345 题：两盒巧克力轮流吃：两堆 Nim；多盒异或；吃最后一块输（index，code/，tests/）
  normal-mixture-coin/ 第 346 题：抛硬币选 N(0, 1) 或 N(0, 4)：密度、分布函数、不是正态（index，code/，tests/）
  broken-stick-longer/ 第 347 题：折断木棍再折较长的一段：三角形概率 2 ln 2 − 1（index，code/，tests/）
  svm-vs-logistic/ 第 348 题：SVM 和逻辑回归、分类指标、ROC 的复杂度、离群点（index，code/，tests/）
  tick-data-pipeline/ 第 349 题：逐笔行情：接入、对齐、重采样、特征、清洗、标准化、耗时、加速（index，code/，tests/）
  cs-group-cards/      第 330 题（citsec onsite）：1–100 卡牌群体做市：弃牌、边池、宽度拍卖（index，code/，tests/）
  cs-ols-case/         第 331 题（citsec onsite）：数据题：只用 numpy、pandas 建回归（index，code/，tests/）
  cs-grid-product/     第 332 题（citsec onsite）：3×3 牌阵取乘积：对手每轮压低你选的线（index，code/，tests/）
  cs-frogs/            第 333 题（citsec onsite）：青蛙跳：一只、三只、五只（成功率未知）（index，code/，tests/）
  cs-two-rows/         第 334 题（citsec onsite）：两行三张牌：在和、行和最大值、A 行更大三个合约上做市（index，code/，tests/）
  cs-horse-race/       第 335 题（citsec onsite）：跑到 12 的赛马：选哪匹马、怎么每步换步长（index，code/，tests/）
  cs-ambulance/        第 336 题（citsec onsite）：急救车调度案例：哪里紧张、3 辆车放哪、调车 20 分钟（index，code/，tests/）
  cs-qr-cross-section/ 第 337 题（citsec onsite）：QR 一面研究讨论：高度相关的股票怎么学横截面关系；数据很吵怎么办（index，code/，tests/）
  cs-qr-regression-chain/ 第 338 题（citsec onsite）：QR 一面：线性回归连环问（闭式解、共线、丢特征、岭、Lasso、坐标下降、n − 1）（index，code/，tests/）
  cs-qr-feature-choice/ 第 339 题（citsec onsite）：QR 二面：100 个特征选 1 个、两个特征的相关范围、共线下的扰动、一百万个特征（index，code/，tests/）
  cs-qr-corr-triangle/ 第 340 题（citsec onsite）：QR 三面：corr(x, y)、corr(y, w) 给定时 corr(x, w) 的范围；两个方向的回归斜率（index，code/，tests/）
  cs-rpn-calculator/   第 341 题（citsec onsite）：QR 四面 coding：逆波兰计算器，运算符有名字、元数、函数（index，code/，tests/）
  jump-pet-claims/     第 350 题（jump onsite）：数据题：宠物保险，预测每只宠物第二年的理赔总额（index，code/，tests/）
  jump-r2-corr-metrics/ 第 351 题（jump onsite）：R² 和相关系数：为什么相等、优化哪个、四个指标、量级什么时候重要、价格和收益率（index，code/，tests/）
  jump-cv-ridge/       第 352 题（jump onsite）：交叉验证：怎么做、会出什么问题、噪声大时怎么选特征；随机森林、boosting、岭回归（index，code/，tests/）
  jump-pizza-cuts/     第 353 题（jump onsite）：三面：披萨随机切 n 刀的期望块数（index，code/，tests/）
  jump-hermitian-poly/ 第 354 题（jump onsite）：三面：Hermitian 矩阵满足 A^5 + A^3 + A = I，A 是不是 I（index，code/，tests/）
  jump-bivariate-normal/ 第 355 题（jump onsite）：三面：二元正态的两个条件期望（index，code/，tests/）
  jump-dice-first-one/ 第 356 题（jump onsite）：三面：掷骰子到第一次出现 1，以及已知之前没见过 2（index，code/，tests/）
  jump-no-intercept-bias/ 第 357 题（jump onsite）：三面：真实关系有截距，拟合时漏掉截距，斜率偏多少（index，code/，tests/）
  jump-orderbook-trades/ 第 358 题（jump onsite）：四面 coding：简化订单簿，成交从离成交价最远的档位吃起（index，code/，tests/）
  jump-max-variance/   第 359 题（jump onsite）：五面：取值在 [−1, 1] 的随机变量，方差最大是多少（index，code/，tests/）
  jump-bishops/        第 360 题（jump onsite）：五面：n×n 棋盘上最多放几个互不攻击的象（index，code/，tests/）
  jump-nested-uniform/ 第 361 题（jump onsite）：五面：嵌套的均匀数第一次小于 1 平均在第几步（index，code/，tests/）
  jump-ridge-chain/    第 362 题（jump onsite）：五面：岭回归连环问（闭式解、用途、特征放大 2 倍、复制特征、向 β₀ 收缩）（index，code/，tests/）
  jump-rw-stopping/    第 363 题（jump onsite）：五面：随机游走在 ±N 吸收的期望步数、游戏价格和最优停止（index，code/，tests/）
  jump-coin-flip-game/ 第 364 题（jump onsite）：另一份面经：一排硬币每次翻连续 k 枚，n = 2025、k = 50 谁赢（index，code/，tests/）
  jump-majority-vote/  第 365 题（jump onsite）：另一份面经：扫一遍找多数元素（LeetCode 169），以及追问（index，code/，tests/）
  poly-reciprocal/      第 82 题：多项式在 1..100 上等于 1/n，求 p(101)（index，code/ tests/）
docs/                  生成好的网站（不要手改）
_freeze/               代码块的运行结果缓存（不要手改）
```

## 按公司和轮次归档

| 公司 · 轮次 | 题目 |
|---|---|
| Headlands · on-site | 1 均匀重采样，2 依赖排序，14 主观题，15 改参数后回测变好，16 15 分钟 alpha 交易多少，17 主观题（交易 vs AI；改 Python），18 数逆序对，19 最近 k 个数的方差，20 丢了登机牌的乘客，21 用成交量构造 alpha，22 推特帖子变成收益信号，23 市场 beta 和行业 beta，24 R² 更高为什么赚得更少，25 验证日频信号要多少数据，26 同样 p 值不同样本量，27 用 OLS 做岭回归，28 单车道车队数，29 乘客看到的上座率，31 乱序消息的键值表，32 可配置的价格阶梯，33 C++ 调试：任务分配给最少的机器，34 数 abc 子序列，35 岭回归相对 OLS 的变化，36 岭回归惩罚与约束形式，37 加入自变量后 ŷ_old 与 Δŷ 的相关，38 合并 R² 的上下界，39 100 枚硬币多于 60 个正面，40 加入 X2 后系数变号，41 无盖鱼缸面积最小，42 两个有序数组的中位数，43 回测好实盘不赚钱，44 夏普相同的 HFT 与 MFT |
| Headlands · 第一轮 | 总结页，3 随机子空间投影，45 回归的 confidence 与样本量，46 滚动训练的标准差时序图，47 Fibonacci 路径计数，48 优化 A @ B @ X，49 优化 A^k @ x，50 A @ B 元素之和，51 样本对平方距离之和，52 list 和 tuple，53 generator 和 list，54 OLS 的假设，55 A/B 测试，56 胜率置信区间的交易数，57 p 值，58 OLS 与损失函数，59 正则化，60 行情 500ms 延迟，61 说服同事改进有效，62 自动交易系统设计，63 C++ 和 Python，64 智能指针，65 按成交额取 top K，66 订单队列，67 内存池，68 无锁数据结构，69 带增量的栈，70 买卖股票 I/II，71 打家劫舍，72 合并区间，73 好的假设与 R² 的问题，74 线性回归之外的模型，75 按数据分布随机生成，76 微观结构信号，77 正交回归，78 选择偏差与相关，79 类别特征聚类，80 as-of join，81 C++17 与构造函数，83 OOP 事件过滤器，84 ticker 变成 64 位整数，85 不同频率的特征，86 历史很短的新特征，87 可变默认参数，88 显著性和检验力，89 尾递归，90 约瑟夫环，91 回归的 H0 与 MLE，92 R² 能否为负，93 对冲比例，94 稳健超参数，95 加第 101 个特征，96 1000 个变量的回归，97 ARIMA 的假设，98 过拟合与回测，99 抽数游戏，100 10,000 选 30 |
| Three Red Partners | 4 订单簿 code test，5 TWAP 母单识别 |
| Arrowstreet · on-site | 6 风险资产与现金，7 两项风险资产，8 自相关与反向回归，9 交互项与衰减偏差，30 两个 Sharpe 组合的最大 Sharpe |
| HRT · 第一轮 | 10 岛屿与飞地，11 骰子游戏，12 判断正方形，13 交换恢复 a² = b |
| Optiver | 105 TPU 笔试（低延迟交易芯片）：总览、基础三页、问题拆解、工具、四个实验、v1–v5、代码拆解两页、复盘 |
| Optiver OA | 总览页，230 累计和第一次是 6 的倍数，231 两枚骰子的和是 3 或 10，232 四枚骰子的和是奇数，233 61 枚硬币放 15 个盒子，234 两枚骰子的乘积是质数，235 翻倍或减半 5 次的期望利润，236 10 天后恰好回到 100，237 2 的概率翻倍的骰子掷出对子，238 10 个正态数最大两个之积，239 两支飞镖距离小于边长，240 63 美元加倍下注，241 越过 100 的最后一次是 2，242 生到女孩多于男孩，243 按点数分栏累计到 100，244 5 次内碰到平方数，249 两人掷骰子你更大，250 一百万以下的完全幂，251 高亮 80 分的百分位，252 34、73、144、253、400、577 的下一项，253 直角折线的长度，254 折棍成锐角三角形，255 各抛两枚硬币你正面更多，256 轮流掷出 1、朋友先手，257 1–6 取三个号码之积，258 抽一方一圆，259 2、5、10、26、75、206 的下一项，260 两行数字残图，261 两个输入预测输出，262 第三大减第三小，263 只数 1 和 6 的点数和，264 概率 i/5050 的集券，265 硬币正面的比例，266 长 3/4 的针穿两条线，267 百米赛跑，268 球在 3.25 秒的高度，269 缺 A 对 B，270 两条回归线，271 罚球 50/100 到 200 次，272 两个粒子随机游走，273 三个种群，274 第六次考试，275 两个班，276 四只基金，277 有向图走 100 步，278 房屋缺失值，279 三枚有偏骰子，280 散点图预测 Y（含另一版），281 B 是 A、C 的线性组合，282 汽车品牌，283 扔掉 10 张后下一张是红牌，284 四枚骰子最小三个之和为 3，285 两枚骰子的和是 7，286 60% 硬币从 10 押到 20，287 4 × 4 网格相向随机走不相遇，288 两枚骰子差大于 2，289 三个两位数之和是三位数，290 掷到大于 4 为止的点数和，291 两位数个位大于十位，292 三张牌点数乘积的期望，293 两个三位数之差是两位数，294 1–9 取两个不同数和至少 10，295 8 枚硬币出现三连，296 骰子左右走到离原点 10 步，297 100 枚硬币去掉一正一反，303 八边形对顶的两个粒子，304 三张牌按不降顺序，305 13 张牌没有 A，306 三枚骰子能凑出 5，307 10 × 10 网格中心走到边界，308 三色各 10 个抽到剩两色，309 10 美元掷 10 次破产，310 六枚骰子至少三个相同，311 掷到连续两次相同，312 三色各 10 个前三个颜色不同，313 某点数出现超过 100 次就停，314 十边形懒惰游走到对面，315 三张牌点数两两相差至少 2，316 1 到一百万含数字 7，317 从 30 开始加减 1 十次，318 6 枚硬币至多 3 个正面，319 六边形随机游走的回访时间，320 两人各掷两次十面骰和相等，321 6 枚硬币正面多于反面，322 终面 |
| citsec onsite | 330 1–100 卡牌群体做市，331 数据题：手写 OLS、one-hot、交互项，332 3×3 牌阵取乘积，333 青蛙跳，334 两行三张牌做市，335 跑到 12 的赛马，336 急救车调度案例，337 QR 一面研究讨论，338 QR 一面线性回归连环问，339 QR 二面特征选择与共线，340 QR 三面两道相关系数题，341 QR 四面逆波兰计算器 |
| jump onsite | 350 数据题：宠物保险理赔，351 二面：R² 与相关系数、指标，352 二面：交叉验证、树模型、岭回归，353 三面：披萨切 n 刀，354 三面：Hermitian 矩阵方程，355 三面：二元正态条件期望，356 三面：掷到 1、之前没有 2，357 三面：漏掉截距的偏差，358 四面 coding：简化订单簿，359 五面：方差的最大值，360 五面：象的最多个数，361 五面：嵌套均匀数，362 五面：岭回归连环问，363 五面：吸收随机游走与最优停止，364 另一份：翻硬币游戏，365 另一份：多数元素 |
| Five Rings | 奖池题：101 奖池怎么读、押哪边，102 押 1 美元赚、押 5 美元亏，103 最优金额与“我加钱和你加钱”，104 两个奖池的套利；132 空格放随机数，133 随机打字数单词（两页），134 轮盘奖金，140 有代价的猜数，141 五人 app 公平抽人，146 玩具成对抵消，147 三人抽牌做市，161 演唱会抽票，162 百家乐天牌，163 两排购物车，164 均匀数之和的尾巴，165 两轮掷骰子，166 红黑牌轮流拿同色，167 教皇选举，168 两个正态的平方和，169 两孩家庭的赔率，170 秘书问题，171 多人石头剪刀布淘汰，172 三明治平分，173 带成本的重玩，174 毒酒和老鼠，175 随机游走覆盖时间，176 [0, 1] 扑克，177 百家乐和轮盘的大胆下注，186 机器人和产品，187 平方分骰子，188 重现抛硬币，189 生成正态，190 蚂蚁爬台阶，191 付费重掷，192 掷到 1 成功的串长，193 格子特殊线（奖池题的 3 对 5 版本补在 101–104，“第一个没创新高”补在第 99 题） |
| Jane Street · onsite | 106 d9 做市、对冲与重掷，107 Zany dice，108 体育预测，109 Monopoly 加倍，110 筹码投资组合，111 太空飞船运货（三页），112 3×3 格子游戏做市（两页），113 在线销售，114 卡牌游戏与做市，115 Excel 抽奖，116 骰子找 60，117 硬币对冲与借钱，118 骰子做市和特殊筹码，119 三色骰子乘积，120 蛇梯棋做市（两页），121 世界杯做市（两页），122 基础做市（两页），123 面包店可颂，129 硬币选择游戏，130 暗牌比差值，131 投球比赛 |
| Jane Street · r1–r3 | 124 购买卡牌与石头剪刀布，125 100 人换队，126 红蓝翻牌最优停止，127 沙漏煮蛋，128 六按钮两轮决策，135 随机放球取球，136 随机奖品密封报价，137 骰子加价拍卖，138 平方数出局停止，139 老鼠和奶酪，142 建塔招募摧毁，143 抢 1 号位，144 一百张卡片，145 重掷骰子比大小，148 电梯停几次，149 巧克力网格断开，150 选数分代币，151 带硬币的石头剪刀布，152 绿红蓝摸球，153 三个盒子扔球，154 掷到 4 的最大值，155 麦片盒玩具，156 减 10 选数，157 面包店蛋糕，158 未知偏差硬币，159 先到 4 次，160 画点骰子，178 硬币重抛券，179 锦标赛报名，180 绿皮书掷骰子，181 老虎机试探，182 claim 牌堆，183 4×4 马步，184 连 k 子 coding，185 互质取数，194 骰子平方与中位数，195 面数递减的骰子，196 掷骰子抢钱，197 两个公交站，198 均匀数的中位数，199 随机翻号的正态，207 好球坏球随时停，208 吃蛋糕判断口味，209 抽屉里的袜子，210 三人抢礼物，211 面条打结，212 围圈传牌，213 六个球单调序列，图片题1–2 原图存档，222 红绿灯，223 三条腿圆桌，224 二手车，225 花钱重来三题，226 报数最高者付钱，227 多人选箱子，228 盖楼招人拆楼，229 买画验货权 |
| Flow Traders | 200 三颗骰子之和，201 两颗骰子取较小，202 骰子和做市与 Kelly，203 二元赌局的 Kelly，204 位数做市，205 标签全错的盒子，206 行为题三问 |
| GQS · onsite | 214 不同点数个数，215 不降序列，216 OLS 与岭回归，217 R² 与主成分，218 Fibonacci 快速幂，219 重掷骰子，220 等相关的范围，221 全排列，245 二维游走的相关，246 模式的等待与次数方差，247 重叠公式，248 反转与尾部求和，298 相邻异色对，299 两个半平面事件，300 XᵀX 与条件数，301 测试 R² 排查，302 最小缺失正整数，323 稀疏内积与哈希，324 岭回归 λ 的尺度，325 黑箱凸优化，326 分析师目标价信号，327 残差连接，328 Lasso 选变量与重新拟合，329 线段相交，342 扔鸡蛋，343 卷积神经网络，344 蒙特卡洛估计 π，345 两盒巧克力，346 正态混合，347 折木棍，348 SVM 与逻辑回归，349 逐笔数据流程 |
| 杂题 | 82 多项式 p(n) = 1/n 求 p(101) |

第 10–13 题的 Python 以练习 notebook 里的代码为金标准（原样保留函数体），C++ 一一对应；测试会编译 C++，在随机输入上和 Python、以及独立的暴力解逐项比较。

## 本地运行

```bash
pip install quarto-cli jupyter numpy scipy pandas matplotlib statsmodels scikit-learn pytest mpmath
quarto preview              # 本地预览，改完自动刷新
quarto render               # 生成到 docs/
pytest problems             # 跑所有测试
```

网站是黑底白字：主题在 `custom.scss`（基于 Bootswatch 的 darkly），图的配色在 `shared/plotstyle.py`。

画图用到中文字体 Noto Sans CJK SC；Linux 上装 `fonts-noto-cjk`，macOS 自带的苹方也可以（改 `shared/plotstyle.py` 里的字体名）。

## 上线

网站已经上线：<https://bj1307.github.io/notes/>（GitHub Pages，来源是 `main` 分支的 `/docs` 文件夹）。
改完讲义后运行 `quarto render`，把 `docs/` 和 `_freeze/` 一起提交推送，网站会在一两分钟内自动更新。
