"""考场版：LeetCode 198 打家劫舍。

输入（标准输入）：第一个数是房子数 n，后面 n 个数是每家的钱。输出最多能偷到的钱。
"""
import sys


def rob(nums):
    prev2, prev1 = 0, 0                 # f[i-2]、f[i-1]：到上上家、上一家为止的最好
    for x in nums:
        prev2, prev1 = prev1, max(prev1, prev2 + x)   # 不偷，或者偷；右边用的都是旧值
    return prev1


def main():
    tok = sys.stdin.read().split()
    n = int(tok[0])
    print(rob([int(x) for x in tok[1:1 + n]]))


if __name__ == "__main__":
    main()
