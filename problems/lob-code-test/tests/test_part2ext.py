"""Part 2 的两个拓展：单张删除里有多少能用扫单认出；按块重抽的区间比逐个重抽宽。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import part2ext as E  # noqa: E402


def test_single_order_cases():
    C = E.single_order_cases()
    L1, L2 = C[C.L == 1], C[C.L >= 2]
    assert 0.25 < L1.swept.mean() < 0.5 and L2.swept.mean() > L1.swept.mean()


def test_block_interval_wider():
    rng = np.random.default_rng(0)
    t = np.arange(4000) * 100_000                      # 每 0.1 秒一个样本
    common = np.repeat(rng.standard_normal(400), 10)   # 每 10 个相邻样本共享一个成分
    p = common + rng.standard_normal(4000)
    y = common + rng.standard_normal(4000)
    icv, ci_iid, ci_blk, G = E.ic_intervals(p, y, t, block_us=1_000_000, reps=300)
    assert (ci_blk[1] - ci_blk[0]) > 1.5 * (ci_iid[1] - ci_iid[0])
