"""考场版：Σ 1/(2k − 1)，k = 1..50；以及近似 ½ ln n + ln 2 + γ/2。"""
from math import log
n = 50
print(sum(1 / (2 * k - 1) for k in range(1, n + 1)), 0.5 * log(n) + log(2) + 0.5772 / 2)
