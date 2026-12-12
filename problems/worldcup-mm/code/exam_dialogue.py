# 考场版（第二页）：Q4–Q7 每一步的报价，手算就能复现
def quote(fair, inv):                     # 中点 = 估值 − 持仓（空头往上挪）；中点 < 15 价差 2，否则 4
    mid = fair - inv
    h = 1 if mid < 15 else 2
    return mid - h, mid + h

def sell_to(fair, lots, step=0.0):        # 客户在卖价连续买 lots 份；知情时每份估值再加 step
    inv, out = 0, []
    for _ in range(lots):
        px = quote(fair, inv)[1]
        inv -= 1; fair += step
        out.append((px, *quote(fair, inv)))
    return out

print("Q4 南非球迷：", sell_to(19, 5))
print("Q5 官员买墨西哥：", sell_to(86, 3, step=2))
print("Q6 加拿大第一份卖在 75，然后改用东道主估值 82：", [(75, *quote(82, -1))] + [(px, *quote(f, i)) for px, f, i in ((85, 83, -2), (87, 84, -3))])
print("Q7 北美：我们的买价之和 93.25 + 85 =", 93.25 + 85, "> 对方卖价 175 → 别人可以买组合、卖给我们，赚", 93.25 + 85 - 175)
print("Q7 亚洲：我们的卖价之和 50.5 + 4.5 =", 50.5 + 4.5, "= 对方买价 55 → 没有套利")
