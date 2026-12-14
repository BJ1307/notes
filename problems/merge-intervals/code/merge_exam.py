"""考场版：LeetCode 56 合并区间。

输入（标准输入）：第一个数是区间个数 n，后面 n 对“开始 结束”。输出合并后的区间，每行一个。
"""
import sys


def merge(intervals):
    out = []
    for s, e in sorted(intervals):              # 按开始排序，开始相同再按结束
        if out and s <= out[-1][1]:             # 开始不超过最后一段的结束：重叠
            out[-1][1] = max(out[-1][1], e)     # 延长，要取较大值
        else:
            out.append([s, e])                  # 不重叠：开一段新的
    return out


def main():
    tok = [int(x) for x in sys.stdin.read().split()]
    n = tok[0]
    intervals = [[tok[1 + 2 * i], tok[2 + 2 * i]] for i in range(n)]
    for s, e in merge(intervals):
        print(s, e)


if __name__ == "__main__":
    main()
