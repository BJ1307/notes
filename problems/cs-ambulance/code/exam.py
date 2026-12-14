"""考场版：一张表做完 EDA（什么时候、哪里最紧张），一个函数算 Erlang C，一个循环做 MEXCLP 贪心加车。"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "code")
import cs_ambulance as A

Z = A.city(); home = A.base_fleet(Z)
S, B = A.simulate(Z, A.calls(Z, seed=1), home, seed=2)       # 考场上这一步是 pd.read_csv(...)
print(S.pivot_table(index="day", columns="hour", values="resp", aggfunc="mean").iloc[:, [3, 9, 15, 19, 22]].round(1))
by = S.groupby("borough").agg(呼叫=("t", "size"), 平均响应=("resp", "mean"), 平均排队=("wait", "mean"))
by["车"] = pd.Series(home).map(Z.borough).value_counts(); by["每车呼叫"] = by.呼叫 / by.车
print(by.round(2))

def erlang_c(a, n):                                          # a = λ·E[S]，n 辆车
    t = np.cumprod(np.r_[1.0, a / np.arange(1, n + 1)])      # a^k / k!
    tail = t[n] * n / (n - a)
    return tail / (t[:n].sum() + tail)
print("晚高峰负载 50 辆、55 辆车：要等的概率", round(erlang_c(50, 55), 3))

cover = A.coverage_matrix(Z, hour=18, target=10); w = A.zone_weight(Z, range(17, 23)); q = 0.7
h = list(home)
for _ in range(3):                                           # MEXCLP：q^k (1 − q) 是第 k + 1 辆车的边际覆盖
    k = cover[:, h].sum(1)
    gain = (w[:, None] * cover * (q ** k * (1 - q))[:, None]).sum(0)
    h.append(int(gain.argmax())); print("加到片区", h[-1], Z.borough[h[-1]], "边际收益", round(gain.max(), 3))
