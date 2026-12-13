"""考场版：买家价值 1.5 × (lo + P)/2，和 P 比。"""
for lo in (0, 10):
    ok = [P for P in range(lo + 1, 101) if 1.5 * (lo + P) / 2 >= P]
    print(f"X ~ U[{lo},100]：能成交的价格", (ok[0], ok[-1]) if ok else "没有", "P = 40 时买家值", 1.5 * (lo + 40) / 2)
