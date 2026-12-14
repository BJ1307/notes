"""第 90 题：约瑟夫环的一个变体 F(N, k)。

规则：0, 1, …, N−1 顺时针排成一圈，从 0 开始。每一步从“当前位置”出发，删掉前方第 k 个还在的数，
然后把“当前位置”移到被删的数之后的下一个还在的数，继续绕圈。最后剩下的那个数记为 F(N, k)。

关键的对应：当前位置自己算第 1 个，前方第 k 个就是第 k+1 个，所以这就是“每数到第 m = k+1 个就删”的
标准约瑟夫问题，计数从 0 号开始：F(N, k) = J(N, k+1)，其中 J(1) = 0，J(n) = (J(n−1) + m) mod n。

  simulate(N, k)          按题意一步一步删，返回 (幸存者, 删除顺序)；用列表，O(N²)，只用来对拍和画图
  simulate_rounds(N)      另一种（错误的）理解：每一“轮”都从最小的幸存者重新开始，只对 k = 1
  laps(N, k)              按“绕原来的圆走了几圈”分组：每圈开始时还剩几个、当前数是几、这一圈删了哪些
  f_rec(N, k)             O(N) 递推
  f_rec_table(N, k)       递推的每一行 (n, 上一行的值, 加 m 以后, 模 n 以后)
  f_k1(N)                 k = 1 的闭式：N = 2^a + L（0 ≤ L < 2^a）时 F = 2L
  f_batch(N, k)           批量删除：一圈删掉 ⌊n/m⌋ 个，O(k log N) 步；返回 (答案, 步数, 每一步的记录)
  f_dseq(N, k)            《具体数学》§3.3 的上取整序列：D ← ⌈m·D/(m−1)⌉ 直到 D > (m−1)N，答案 = mN − D
  dseq_table(N, k)        上取整序列的每一项
  op_counts(N, k)         三种算法各做了多少步
"""
from math import ceil


def simulate(N, k):
    alive = list(range(N))
    cur = 0                                   # 当前位置在 alive 里的下标
    order = []
    while len(alive) > 1:
        t = (cur + k) % len(alive)            # 前方第 k 个还在的数
        order.append(alive.pop(t))
        cur = t % len(alive)                  # 删掉以后，原来 t 后面的那个数挪到了下标 t
    return alive[0], order


def simulate_rounds(N):
    """错误的“按轮重置”理解（k = 1）：每一轮都从最小的幸存者开始，删第 2、4、6……个。"""
    alive = list(range(N))
    while len(alive) > 1:
        alive = alive[0::2]
    return alive[0]


def laps(N, k):
    """按“绕原来的圆走了几圈”给每次删除分组：从当前数走到被删的数、再走到新的当前数，
    只要经过了 N−1 → 0 这个接口，就进入新的一圈。返回每圈的 (开始时还剩几个, 开始时的当前数, 这一圈删掉的数)。"""
    alive = list(range(N))
    cur, lap, rows = 0, 0, [(N, 0, [])]
    while len(alive) > 1:
        before = alive[cur]
        t = (cur + k) % len(alive)
        x = alive.pop(t)
        if x < before:                        # 去删它的路上跨过了接口
            lap += 1
            rows.append((len(alive) + 1, before, []))
        rows[-1][2].append(x)
        cur = t % len(alive)
        if alive[cur] < x and len(alive) > 1: # 删完以后移到下一个数时跨过了接口
            lap += 1
            rows.append((len(alive), alive[cur], []))
    return [r for r in rows if r[2]], alive[0]


def f_rec(N, k):
    m, r = k + 1, 0
    for n in range(2, N + 1):
        r = (r + m) % n
    return r


def f_rec_table(N, k):
    m, r, rows = k + 1, 0, [(1, None, None, 0)]
    for n in range(2, N + 1):
        rows.append((n, r, r + m, (r + m) % n))
        r = (r + m) % n
    return rows


def f_k1(N):
    a = N.bit_length() - 1                    # 2^a 是不超过 N 的最大的 2 的幂
    return 2 * (N - (1 << a))


def f_batch(N, k):
    """批量版本。n ≥ m 时，一圈删掉 c = ⌊n/m⌋ 个（位置 m−1, 2m−1, …, cm−1），
    剩下的 n − c 个从位置 cm 开始重新编号；n < m 时用单步递推。"""
    m = k + 1
    sizes = []
    n = N
    while n >= m and n > 1:
        sizes.append(n)
        n -= n // m
    r = 0
    for j in range(2, n + 1):                 # n < m 的部分：普通递推
        r = (r + m) % j
    steps = max(n - 1, 0)
    log = [("递推到", n, None, None, r)]
    for n in reversed(sizes):                 # 往回：从 n − c 个人的答案还原 n 个人的答案
        c, tail = n // m, n % m               # tail = n − cm：位置 cm … n−1 这一段没被动过
        if r < tail:
            new = r + c * m                   # 新编号 0..tail−1 对应旧位置 cm..n−1
        else:
            s = r - tail                      # 新编号 tail.. 对应旧位置 0..cm−1 中没被删的
            new = s + s // (m - 1)            # 每 m−1 个幸存者之后有一个被删掉的位置
        log.append((n, c, tail, r, new))
        r = new
        steps += 1
    return r, steps, log


def dseq_table(N, k):
    m = k + 1
    D, rows = 1, [1]
    while D <= (m - 1) * N:
        D = (m * D + m - 2) // (m - 1)        # 整数版的 ⌈m·D/(m−1)⌉
        rows.append(D)
    return rows


def f_dseq(N, k):
    m = k + 1
    D = dseq_table(N, k)[-1]
    return m * N - D                          # 从 1 编号的答案是 mN + 1 − D，减 1 变成从 0 编号



def order_fenwick(N, k):
    """拓展：完整的删除顺序，O(N log N)。树状数组记每个位置在不在，"排第 t 个还在的"用二进制倍增找。"""
    bit = [0] * (N + 1)
    for i in range(1, N + 1):                 # O(N) 建树：每个节点把自己的和加给父节点
        bit[i] += 1
        j = i + (i & -i)
        if j <= N:
            bit[j] += bit[i]
    LOG = 1 << (N.bit_length() - 1) if N else 0
    order, cur, alive = [], 0, N
    while alive > 1:
        t = (cur + k) % alive                 # 要删的是排第 t 个（从 0 数）还在的
        pos, need, step = 0, t + 1, LOG
        while step:                           # 找前缀和恰好达到 need 的位置
            if pos + step <= N and bit[pos + step] < need:
                pos += step
                need -= bit[pos]
            step >>= 1
        order.append(pos)                     # 树状数组下标从 1 开始，pos + 1 对应数 pos
        i = pos + 1
        while i <= N:
            bit[i] -= 1
            i += i & -i
        alive -= 1
        cur = t % alive
    return order

def op_counts(N, k):
    _, b, _ = f_batch(N, k)
    return {"rec": N - 1, "batch": b, "dseq": len(dseq_table(N, k)) - 1}


if __name__ == "__main__":
    print(simulate(10, 1))
    print(f_rec(1000, 1), f_k1(1000), simulate(1000, 1)[0], simulate_rounds(1000))
    print(f_rec(1000, 10), f_batch(1000, 10)[:2], f_dseq(1000, 10), simulate(1000, 10)[0])
    print(op_counts(1000, 10), op_counts(10**6, 10))
    rows, s = laps(1000, 1)
    for r in rows:
        print(r[0], r[1], len(r[2]), r[2][:4], r[2][-2:])
