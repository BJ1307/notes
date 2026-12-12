"""考场版：按时间顺序写出每个时刻两个沙漏上半部分还剩几分钟，检查 9 分钟。"""
top4, top7 = 0, 0
plan = {0: "翻 4、翻 7、放蛋", 4: "4 漏完，翻 4", 7: "7 漏完，翻 7", 8: "4 漏完，再翻 7", 9: "7 漏完，拿蛋"}
flips = {0: (1, 1), 4: (1, 0), 7: (0, 1), 8: (0, 1), 9: (0, 0)}
t = 0
for nxt in sorted(plan):
    top4, top7 = max(0, top4 - (nxt - t)), max(0, top7 - (nxt - t))     # 走到这个时刻
    t = nxt
    f4, f7 = flips[t]
    top4, top7 = (4 - top4 if f4 else top4), (7 - top7 if f7 else top7)
    print(f"{t:>2} 分钟：{plan[t]:<12} 翻完后上半部分 4 分钟沙漏 {top4}，7 分钟沙漏 {top7}")
