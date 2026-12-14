"""考场版（Python）：每行是（时间, 代码, 交易所）；查询时间不晚于 t0、代码和交易所都相等的最新一行。
输入输出和 asof_exam.cpp 相同。"""
import sys
from bisect import bisect_right, insort


class Asof:
    def __init__(self):
        self.rows = []
        self.idx = {}                                   # (代码, 交易所) → [(时间, 行号), …]

    def add(self, ts, sym, venue):
        i = len(self.rows)
        self.rows.append((ts, sym, venue))
        v = self.idx.setdefault((sym, venue), [])
        if not v or v[-1] <= (ts, i):
            v.append((ts, i))                           # 按时间到达：追加到末尾
        else:
            insort(v, (ts, i))                          # 乱序到达：二分插入
        return i

    def query(self, t0, sym, venue):
        v = self.idx.get((sym, venue))
        if not v:
            return None
        p = bisect_right(v, (t0, float("inf")))         # 第一个晚于 t0 的位置
        return v[p - 1][1] if p else None


def main():
    t = Asof()
    out = []
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        cmd, ts, a, b = parts[0], int(parts[1]), parts[2], parts[3]
        if cmd == "ROW":
            t.add(ts, a, b)
        else:
            r = t.query(ts, a, b)
            out.append("NONE" if r is None else str(r))
    print("\n".join(out))


if __name__ == "__main__":
    main()
