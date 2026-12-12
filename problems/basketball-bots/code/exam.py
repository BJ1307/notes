"""考场上的手算：投球比赛。"""
T = [(10, 1.00), (20, 0.45), (30, 0.28), (40, 0.20), (50, 0.15), (100, 0.06)]
print("每投的期望：", [(s, round(s * p, 1)) for s, p in T])
# 对手一：每次 10 分。逐级加码：第 k 次没中，就落后 10k 分，下一投要比上一投多 10 分才能一次反超
miss, ladder = 1.0, [20, 30, 40, 50]
for k, s in enumerate(ladder, 1):
    p = dict(T)[s]
    miss *= 1 - p
    print(f"前 {k} 投（{ladder[:k]}）之内领先的概率：1 − {round(miss, 4)} = {round(1 - miss, 4)}")
print("四次都没中：落后 40；没有 60 分，50 只能追平，要么投 100（6%），要么分两次追")
# 最后一投（后手），落后 d：只有分数大于 d 的目标能赢
for d in (15, 35, 50, 20):
    ok = [(s, p) for s, p in T if s > d]
    best = max(ok, key=lambda x: x[1]) if ok else None
    print(f"落后 {d}：能赢的目标 {[s for s, _ in ok]}，选 {best[0]}（{best[1]:.0%}）" + ("；平局算一半时 20 只有 22.5%，仍选 30" if d == 20 else ""))
# 对手二：一直投 100 直到命中，10 投里一次都没中的概率
print("对手二 10 投都没中 100：", round(0.94 ** 10, 3), "；你一直投 10 的获胜概率约等于它")
