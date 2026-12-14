"""Part 1 考场版（Python）：一本编号账 + 两边各一张“价格 → 总量”的表和一个排好序的价格列表。
从标准输入读 csv，向标准输出写 timestamp,price,side + 两边各 5 档。"""
import bisect
import sys


def main():
    qty = [{}, {}]                     # 0 买、1 卖：价格 → 这一档的总量
    prices = [[], []]                  # 两边各一个从小到大排好的价格列表
    orders = [{}, {}]                  # 编号 → (价格, 数量)；编号只在同一边唯一

    def bump(k, p, dq):                # 价位 p 的总量加 dq，减到 0 就删档
        Q = qty[k]
        if p not in Q:
            Q[p] = 0
            bisect.insort(prices[k], p)
        Q[p] += dq
        if Q[p] == 0:
            del Q[p]
            prices[k].pop(bisect.bisect_left(prices[k], p))

    sys.stdin.readline()               # 跳过表头
    out = [",".join(["timestamp,price,side"] + [f"bp{i},bq{i}" for i in range(5)] + [f"ap{i},aq{i}" for i in range(5)])]
    for line in sys.stdin:
        t, s, a, i, p, q = line.rstrip("\n").split(",")
        k, p, q = (s == "a"), int(p), int(q)
        if a != "a":                   # 删除或修改：先把原来的整张撤下
            op, oq = orders[k].pop(i)
            bump(k, op, -oq)
        if a != "d":                   # 新增或修改：按新价格、新数量挂上
            orders[k][i] = (p, q)
            bump(k, p, q)
        row = [t, str(p), s]
        for side, best in ((0, prices[0][:-6:-1]), (1, prices[1][:5])):
            for pp in best:
                row += [str(pp), str(qty[side][pp])]
            row += ["0", "0"] * (5 - len(best))
        out.append(",".join(row))
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
