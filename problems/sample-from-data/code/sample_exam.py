"""考场版：按一组数的经验分布生成新数（逆分布函数 + 相邻两点线性插值）。

输入（标准输入）：第一行 n m seed，然后 n 个数。输出 m 个新数，每行一个。
"""
import sys

import numpy as np


def sample_like(x, m, seed):
    if len(x) == 0:
        raise ValueError("empty data")
    x = np.sort(np.asarray(x, dtype=float))   # x[0] ≤ … ≤ x[n-1] 放在分位数 0, 1/(n-1), …, 1
    if len(x) == 1:
        return np.full(m, x[0])
    rng = np.random.default_rng(seed)
    pos = rng.random(m) * (len(x) - 1)        # [0, n-1) 上均匀的位置
    i = pos.astype(int)                       # 左边的下标
    return x[i] + (pos - i) * (x[i + 1] - x[i])   # 相邻两个之间线性插值


def main():
    tok = sys.stdin.read().split()
    n, m, seed = int(tok[0]), int(tok[1]), int(tok[2])
    x = [float(v) for v in tok[3:3 + n]]
    print("\n".join(f"{v:.12g}" for v in sample_like(x, m, seed)))


if __name__ == "__main__":
    main()
