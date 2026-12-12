"""考场版：B 用平均 10 张代替，用公式 n* = √(VO) − O；每轮只比较两个候选：只看这一轮的 n*，或者买到 25 张让 A 下一轮不买。"""
from math import sqrt

prizes = [("美食", 40), ("现金券", 100), ("电子产品", 150), ("旅行", 200), ("美食", 60),
          ("现金券", 80), ("旅行", 300), ("电子产品", 250), ("美食", 50), ("现金券", 30)]
rate = {"现金券": 0.10, "电子产品": 0.20, "美食": 0.05, "旅行": 0.15}


def others(t, prev):                                   # 第 t 轮其他人（B 取平均 10）
    kind, v = prizes[t]
    return max(0, 25 - prev) + 10 + int(rate[kind] * v + 0.5) + (20 if kind == "电子产品" else 0)


def profit(n, v, o):                                   # 买 n 张的期望利润（其他人 o 张）
    return n * v / (n + o) - n if n + o > 0 else 0.0


def best(v, o):                                        # 只看这一轮的最优票数
    return max(0, round(sqrt(v * o) - o))


def plan(first=5):
    prev, out = 0, []
    for t in range(first, len(prizes)):
        v, o = prizes[t][1], others(t, prev)
        cands = {best(v, o), max(25, best(v, o))}      # 两个候选：只看这一轮，或者至少买 25
        def score(n):
            if t + 1 == len(prizes):
                return profit(n, v, o)
            v2, o2 = prizes[t + 1][1], others(t + 1, n)
            return profit(n, v, o) + profit(best(v2, o2), v2, o2)
        n = max(cands, key=score)
        out.append(n)
        prev = n
    return out


if __name__ == "__main__":
    print(plan())
