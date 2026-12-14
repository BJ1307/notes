"""考场版（Python）：约瑟夫环 F(N, k)。输入每行 N k，输出：O(N) 递推、k = 1 的闭式、O(k log N) 的上取整序列（不适用的输出 -）。"""
import sys


def F(N, k):                        # O(N)：F(1) = 0，F(n) = (F(n−1) + m) mod n
    r, m = 0, k + 1
    for n in range(2, N + 1):
        r = (r + m) % n
    return r


def F1(N):                          # k = 1：N = 2^a + L 时答案 2L
    return 2 * (N - (1 << (N.bit_length() - 1)))


def Ffast(N, k):                    # O(k log N)：D ← ⌈m·D/(m−1)⌉，直到 D > (m−1)N
    if k == 0:
        return N - 1                # m = 1：每次删当前的，最后剩 N − 1
    m, D = k + 1, 1
    while D <= (m - 1) * N:
        D = (m * D + m - 2) // (m - 1)
    return m * N - D


def main():
    tok = sys.stdin.read().split()
    for i in range(0, len(tok), 2):
        N, k = int(tok[i]), int(tok[i + 1])
        a = str(F(N, k)) if N <= 2_000_000 else "-"
        b = str(F1(N)) if k == 1 else "-"
        print(a, b, Ffast(N, k))


if __name__ == "__main__":
    main()
