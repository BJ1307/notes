"""用模拟数据运行考场代码 r2corr_exam.py。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from r2corr_exam import pnl_with_cost, report, to_returns  # noqa: E402

rng = np.random.default_rng(0)
s = rng.normal(size=5000)
y = 0.3 * s + rng.normal(size=5000)
for name, p in (("0.3*s", 0.3 * s), ("0.9*s", 0.9 * s)):
    print(name, {k: round(float(v), 4) for k, v in report(y, p).items()})

ret = 0.01 * (0.1 * s + np.sqrt(0.99) * rng.normal(size=5000))
for c in (0.3, 1.0, 10.0):
    print(f"预测乘 {c:>4}：每天平均净收益 {pnl_with_cost(c * 0.001 * s, ret, 0.001) * 1e4:.2f} bp")
price = 100 * np.exp(np.cumsum(ret))
print("价格前 3 个：", np.round(price[:3], 3), " 收益率前 2 个：", np.round(to_returns(price[:3]), 5))
