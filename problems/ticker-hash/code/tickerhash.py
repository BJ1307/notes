"""第 84 题：把股票代码（ticker）变成 64 位整数。

  pack8(s) / unpack8(x)      不超过 8 个 ASCII 字符：每个字符占一个字节，按"大端"放进 64 位（不足补 0）。
                             一一对应、没有碰撞；而且整数的大小顺序和字符串的字典序一致。
  enc37(s) / dec37(x)        字符只有 '.'、0–9、A–Z 时（按 ASCII 顺序），每个字符是 1..37 的一个"数字"（0 表示空位），
                             按 38 进制、固定 12 位编码：38^12 < 2^64，最长 12 个字符，仍然一一对应、保序。
  fnv1a64(s)                 任意长度的字符串 → 64 位哈希（FNV-1a）。会有碰撞，概率按生日问题 ≈ n²/2^65。
  Registry                   启动时从证券主表给每个代码分配 0..N−1 的编号，之后全用编号（数组下标）。
  pack_occ / unpack_occ      拓展：21 个字符的期权代码（OCC）按字段压成 76 位整数，可还原、保序。
"""
import math

import numpy as np

ALPHABET = ".0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"      # 37 个字符按 ASCII 顺序排，编码成 1..37；0 留给"空位"
BASE = len(ALPHABET) + 1                                 # 38 进制
WIDTH37 = 12                                             # 38^12 ≈ 9.0e18 < 2^64 ≈ 1.8e19


def pack8(s):
    b = s.encode("ascii")
    if len(b) > 8:
        raise ValueError("超过 8 个字符")
    return int.from_bytes(b.ljust(8, b"\0"), "big")     # 第一个字符在最高位的字节


def unpack8(x):
    return x.to_bytes(8, "big").rstrip(b"\0").decode("ascii")


def enc37(s):
    if len(s) > WIDTH37:
        raise ValueError("超过 12 个字符")
    x = 0
    for i in range(WIDTH37):                             # 固定 12 位，不足的位是 0（比任何字符都小）
        d = ALPHABET.index(s[i]) + 1 if i < len(s) else 0
        x = x * BASE + d
    return x


def dec37(x):
    digits = []
    for _ in range(WIDTH37):
        x, d = divmod(x, BASE)
        digits.append(d)
    return "".join(ALPHABET[d - 1] for d in reversed(digits) if d)


FNV_OFFSET, FNV_PRIME, MASK = 0xCBF29CE484222325, 0x100000001B3, (1 << 64) - 1


def fnv1a64(s):
    h = FNV_OFFSET
    for byte in s.encode():
        h ^= byte                                        # 先异或一个字节
        h = (h * FNV_PRIME) & MASK                       # 再乘一个大素数（模 2^64）
    return h


def mix64(h):
    """splitmix64 的收尾混合：让每一位都依赖输入的每一位（FNV 的低位混合得不够好）。"""
    h ^= h >> 30
    h = (h * 0xBF58476D1CE4E5B9) & MASK
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & MASK
    return h ^ (h >> 31)


def p_collision(n, bits):
    """n 个键放进 2^bits 个槽，至少一对碰撞的概率（生日问题）：1 − exp(−n(n−1)/2^(bits+1))。"""
    return -math.expm1(-n * (n - 1) / 2 ** (bits + 1))


class Registry:
    """证券主表：代码 ↔ 稠密编号。查字符串只在入口发生一次。"""

    def __init__(self, symbols):
        self.names = list(symbols)
        self.ids = {s: i for i, s in enumerate(self.names)}

    def id(self, s):
        return self.ids[s]

    def name(self, i):
        return self.names[i]


# ---------- 实验数据 ----------
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)



# ---------- 拓展：期权的 OCC 代码按字段压缩 ----------
import datetime as _dt

_EPOCH = _dt.date(2000, 1, 1)


def pack_occ(code):
    """OCC 代码 = 标的（6 位，右补空格）+ 到期日 YYMMDD + C/P + 行权价乘以 1000（8 位数字），共 21 个字符。
    标的按 38 进制 6 位（38^6 < 2^32，占 32 位）；到期日记成 2000-01-01 以来的天数（16 位）；
    看涨看跌 1 位；行权价是不超过 99,999,999 的整数（27 位）。合起来 76 位，字段从高到低排，所以保序。"""
    root, ymd, cp, strike = code[:6].rstrip(" "), code[6:12], code[12], int(code[13:21])
    r = 0
    for i in range(6):
        r = r * BASE + (ALPHABET.index(root[i]) + 1 if i < len(root) else 0)
    days = (_dt.date(2000 + int(ymd[:2]), int(ymd[2:4]), int(ymd[4:])) - _EPOCH).days
    return (((r << 16 | days) << 1 | (cp == "P")) << 27) | strike


def unpack_occ(x):
    strike, x = x & ((1 << 27) - 1), x >> 27
    cp, x = "P" if x & 1 else "C", x >> 1
    days, r = x & 0xFFFF, x >> 16
    digits = []
    for _ in range(6):
        r, d = divmod(r, BASE)
        digits.append(d)
    root = "".join(ALPHABET[d - 1] for d in reversed(digits) if d)
    date = _EPOCH + _dt.timedelta(days=days)
    return f"{root:<6}{date:%y%m%d}{cp}{strike:08d}"


def random_occ(n, seed):
    """随机的 OCC 代码：标的 1–5 个字母，到期日 2000–2099 年之间，行权价 0.001 到 99,999.999。"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        root = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), rng.integers(1, 6)))
        date = _EPOCH + _dt.timedelta(days=int(rng.integers(0, 36500)))
        out.append(f"{root:<6}{date:%y%m%d}{'CP'[rng.integers(2)]}{int(rng.integers(1, 10 ** 8)):08d}")
    return out

def uniforms01(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


def random_tickers(n, seed):
    """n 个不重复的 1–5 个大写字母的代码（像美股）。"""
    u = uniforms01(seed, 12 * n)
    out, seen, t = [], set(), 0
    while len(out) < n:
        L = 1 + int(u[t % len(u)] * 5)
        t += 1
        s = "".join(chr(65 + int(u[(t + j) % len(u)] * 26)) for j in range(L))
        t += L
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def all_tickers(max_len=4):
    """所有 1..max_len 个大写字母的代码：max_len = 4 时 475,254 个。"""
    import itertools
    import string
    return ["".join(p) for L in range(1, max_len + 1) for p in itertools.product(string.ascii_uppercase, repeat=L)]


def collision_pairs(hashes, bits):
    """只保留哈希的低 bits 位（相当于一张 2^bits 个槽的表），数有多少对键落在同一个槽。"""
    from collections import Counter
    c = Counter(h & ((1 << bits) - 1) for h in hashes)
    return sum(v * (v - 1) // 2 for v in c.values())


def collision_table(keys, bits_list=(20, 24, 28, 32, 36)):
    raw = [fnv1a64(k) for k in keys]
    mixed = [mix64(h) for h in raw]
    n = len(keys)
    return [(b, collision_pairs(raw, b), collision_pairs(mixed, b), n * (n - 1) / 2 / 2 ** b) for b in bits_list]


if __name__ == "__main__":
    for s in ["AAPL", "BRK.B", "A", "GOOGL"]:
        x = pack8(s)
        print(f"{s:6s} pack8 = 0x{x:016X} -> {unpack8(x)!r}   enc37 = {enc37(s)} -> {dec37(enc37(s))!r}   fnv1a64 = 0x{fnv1a64(s):016X}")
    ts = sorted(random_tickers(5000, 1))
    print("保序：", all(pack8(a) < pack8(b) for a, b in zip(ts, ts[1:])), all(enc37(a) < enc37(b) for a, b in zip(ts, ts[1:])))
    for row in collision_table(all_tickers(4)):
        print("低 %d 位：FNV 碰撞 %d 对，混合后 %d 对，随机函数的期望 %.1f 对" % row)
    for n in (10_000, 1_000_000, 100_000_000):
        print(f"n={n:,}: 64 位哈希至少一对碰撞的概率 {p_collision(n, 64):.2e}")
    print("log2(38^12) =", 12 * math.log2(38))
