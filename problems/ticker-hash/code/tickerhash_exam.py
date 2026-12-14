"""考场版（Python）：不超过 8 个字符的代码原样装进 64 位；更长的用 FNV-1a 哈希。输入输出和 tickerhash_exam.cpp 相同。"""
import sys


def pack8(s):
    return int.from_bytes(s.encode("ascii").ljust(8, b"\0"), "big")    # 第一个字符在最高字节


def unpack8(x):
    return x.to_bytes(8, "big").rstrip(b"\0").decode("ascii")


def fnv1a64(s):
    h = 0xCBF29CE484222325
    for byte in s.encode():
        h = ((h ^ byte) * 0x100000001B3) & ((1 << 64) - 1)             # 异或、乘素数、截到 64 位
    return h


def main():
    for s in sys.stdin.read().split():
        if len(s) <= 8:
            p = pack8(s)
            print(f"{s} {p:016x} {unpack8(p)} {fnv1a64(s):016x}")
        else:
            print(f"{s} - - {fnv1a64(s):016x}")


if __name__ == "__main__":
    main()
