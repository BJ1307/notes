"""第 52 题：list 和 tuple 的区别；什么时候 tuple 会"变得可变"。

讲义里每一张表都来自这里的函数（CPython 3.13，64 位）：
  growth / predicted_growth   list 逐个 append 时容量怎么长（实测 vs CPython 源码里的公式）
  sizes                       同样 n 个元素，list 和 tuple 各占多少字节
  iadd_demo                   += 对 list 是原地修改（id 不变），对 tuple 是造一个新对象（id 变）
  gotcha                      t = (1, [2]); t[1] += [3] —— 报错，但列表已经被改了
  bytecode                    用 dis 看字节码：常量折叠、+= 的执行步骤
  copies                      tuple(t)、t[:]、copy.copy 返回同一个对象；deepcopy 视内容而定
  broken_dict                 如果"可变的东西"能当 dict 的键，会出什么事
  timings                     创建、下标、遍历、哈希的耗时
  ctypes_hack                 在另一个进程里用 ctypes 硬改 tuple 的槽位（演示用，千万别在正式代码里这么做）
"""
import copy
import dis
import struct
import subprocess
import sys
import textwrap
import timeit

PTR = struct.calcsize("P")                  # 一个指针几个字节：64 位机器上是 8
LIST0 = sys.getsizeof([])                   # 空 list 对象本身的大小（不含元素数组）


def capacity(lst):
    """list 当前分配了几个槽位：(getsizeof − 空 list 的大小) / 指针大小。"""
    return (sys.getsizeof(lst) - LIST0) // PTR


# ---------- 1. list 的容量怎么长 ----------

def growth(n):
    """从空 list 开始 append 0..n-1，每当容量变化记一行 (append 之后的长度, 容量, getsizeof)。"""
    lst, rows, cap = [], [], capacity([])
    for i in range(n):
        lst.append(i)
        c = capacity(lst)
        if c != cap:
            rows.append((len(lst), c, sys.getsizeof(lst)))
            cap = c
    return rows


def predicted_growth(n):
    """按 CPython 的 list_resize 公式推算同一张表。

    Objects/listobject.c：需要 newsize 个槽位而容量不够时，
        new_allocated = (newsize + (newsize >> 3) + 6) & ~3
    即大约 1.125 倍再加 6，然后向下取到 4 的倍数（一次只加 1 个元素时不会触发另一个分支）。
    """
    cap, rows = 0, []
    for size in range(1, n + 1):          # size = append 之后的长度
        if size > cap:
            cap = (size + (size >> 3) + 6) & ~3
            rows.append((size, cap, LIST0 + cap * PTR))
    return rows


def copies_per_append(n):
    """append n 次时，因为扩容而搬运的元素总数（每次扩容把旧元素全部搬一遍，最坏情况）/ n。"""
    total, cap = 0, 0
    for size in range(1, n + 1):
        if size > cap:
            total += size - 1
            cap = (size + (size >> 3) + 6) & ~3
    return total / n


# ---------- 2. 占多少内存 ----------

def sizes(ns):
    """每个 n：tuple(range(n))、list(range(n))（一次建好）、逐个 append 出来的 list 的 getsizeof。"""
    out = []
    for n in ns:
        app = []
        for i in range(n):
            app.append(i)
        out.append((n, sys.getsizeof(tuple(range(n))), sys.getsizeof(list(range(n))), sys.getsizeof(app)))
    return out


# ---------- 3. += 的区别 ----------

def iadd_demo():
    """返回 [(类型, += 之前的 id, 之后的 id, 是否同一个对象, 别名看到的值)]。"""
    rows = []
    a = [1, 2]; alias = a; before = id(a)
    a += [3]                                 # list.__iadd__：原地 extend，返回自己
    rows.append(("list", before, id(a), before == id(a), alias))
    t = (1, 2); alias_t = t; before = id(t)
    t += (3,)                                # tuple 没有 __iadd__，退化成 t = t + (3,)：新对象
    rows.append(("tuple", before, id(t), before == id(t), alias_t))
    return rows


# ---------- 4. 著名的坑：t[1] += [3] ----------

def gotcha():
    """返回 (报的错, 报错之后 t 的值)。"""
    t = (1, [2])
    try:
        t[1] += [3]
    except TypeError as e:
        return str(e), t
    return None, t


def bytecode(src):
    """编译一段代码，返回 [(指令名, 参数的可读形式)]，去掉 RESUME 这类和题目无关的指令。"""
    code = compile(src, "<demo>", "exec")
    return [(ins.opname, ins.argrepr) for ins in dis.get_instructions(code) if ins.opname not in ("RESUME", "CACHE")]


# ---------- 5. 拷贝 ----------

def copies():
    """各种"拷贝"对 tuple 和 list 是否返回同一个对象。"""
    t_imm = tuple(range(3))                  # 只含不可变元素
    t_mut = (1, [2])                         # 含一个 list
    lst = [1, 2, 3]
    return [
        ("tuple(t)", tuple(t_imm) is t_imm, list(lst) is lst),
        ("t[:]", t_imm[:] is t_imm, lst[:] is lst),
        ("copy.copy(t)", copy.copy(t_imm) is t_imm, copy.copy(lst) is lst),
        ("copy.deepcopy(t)：元素都不可变", copy.deepcopy(t_imm) is t_imm, copy.deepcopy(lst) is lst),
        ("copy.deepcopy(t)：含 list", copy.deepcopy(t_mut) is t_mut, None),
    ]


# ---------- 6. 为什么 list 不能当 dict 的键 ----------

class MutableKey:
    """一个"能改、又硬给了 __hash__"的类，模拟"如果 list 可哈希"会怎样。"""

    def __init__(self, items):
        self.items = list(items)

    def __hash__(self):
        return hash(tuple(self.items))       # 哈希值取决于当前内容

    def __eq__(self, other):
        return isinstance(other, MutableKey) and self.items == other.items

    def __repr__(self):
        return f"Key({self.items})"


def broken_dict():
    """把键放进 dict 以后再改它，返回每一步的查找结果。

    小 dict 有 8 个槽，槽号 = 哈希值 & 7。hash((1, 2)) & 7 = 3，hash((1, 2, 4)) & 7 = 5：
    改完以后去 5 号槽找，那里是空的，于是"找不到"。（如果新旧哈希值碰巧落在同一个槽，
    dict 会先比较"是不是同一个对象"，反而能找到——结果全凭运气，这本身就是问题。）
    """
    k = MutableKey([1, 2])
    d = {k: "AAPL"}
    steps = [("放进去之后：k in d", k in d)]
    k.items.append(4)                        # 改了键的内容 → 哈希值变了，但它仍待在旧哈希值对应的槽里
    steps.append(("改了 k（变成 [1, 2, 4]）之后：k in d", k in d))
    steps.append(("用新内容 Key([1, 2, 4]) 去查", MutableKey([1, 2, 4]) in d))
    steps.append(("用旧内容 Key([1, 2]) 去查", MutableKey([1, 2]) in d))
    steps.append(("但遍历 d 还能看到它", list(d)))
    return steps


def hashability():
    """几种对象能不能 hash。"""
    rows = []
    for name, obj in [("(1, 2)", (1, 2)), ("(1, 'a', (2, 3))", (1, "a", (2, 3))), ("(1, [2])", (1, [2])),
                      ("[1, 2]", [1, 2]), ("frozenset({1, 2})", frozenset({1, 2}))]:
        try:
            hash(obj)
            rows.append((name, True, ""))
        except TypeError as e:
            rows.append((name, False, str(e)))
    return rows


# ---------- 7. 速度 ----------

def timings(number=200_000):
    """几个操作的耗时（纳秒/次，取 3 次中最快的）。"""
    setup = "t = tuple(range(1000)); l = list(range(1000)); r = range(5); ts = (1, 2, 3, 4, 5); ls = [1, 2, 3, 4, 5]"
    cases = [
        ("字面量 (1,2,3,4,5) / [1,2,3,4,5]", "(1, 2, 3, 4, 5)", "[1, 2, 3, 4, 5]", number),
        ("从 range(5) 构造 tuple(r) / list(r)", "tuple(r)", "list(r)", number),
        ("下标 t[500] / l[500]", "t[500]", "l[500]", number),
        ("遍历求和 sum(t) / sum(l)，1000 个元素", "sum(t)", "sum(l)", number // 100),
        ("拷贝 t[:] / l[:]，1000 个元素", "t[:]", "l[:]", number // 20),
        ("hash(ts)，5 个元素（list 不能 hash）", "hash(ts)", None, number),
    ]
    out = []
    for name, st, sl, num in cases:
        tt = min(timeit.repeat(st, setup=setup, number=num, repeat=3)) / num * 1e9
        tl = min(timeit.repeat(sl, setup=setup, number=num, repeat=3)) / num * 1e9 if sl else None
        out.append((name, tt, tl))
    return out


# ---------- 8. 硬改 tuple（只为说明"不可变"是语言层面的约定） ----------

CTYPES_HACK = textwrap.dedent("""
    import ctypes, struct
    t = tuple([10 ** 20, 2, 3])                     # 运行时构造，不是编译期常量
    before = (repr(t), id(t))
    PTR = struct.calcsize("P")
    slot = id(t) + tuple.__basicsize__ + 1 * PTR    # 第 1 个槽位（从 0 数）的地址：对象头之后
    new = 999
    ctypes.pythonapi.Py_IncRef(ctypes.py_object(new))                 # 槽位要持有新对象的一个引用
    old = ctypes.cast(slot, ctypes.POINTER(ctypes.py_object)).contents.value
    ctypes.c_void_p.from_address(slot).value = id(new)               # 直接改内存：把指针换掉
    ctypes.pythonapi.Py_DecRef(ctypes.py_object(old))                 # 释放槽位原来持有的引用
    print(before[0], before[1])
    print(repr(t), id(t))
""")


def ctypes_hack():
    """在一个子进程里运行 CTYPES_HACK，返回它的两行输出：改之前、改之后（id 相同）。"""
    r = subprocess.run([sys.executable, "-c", CTYPES_HACK], capture_output=True, text=True, timeout=60)
    return r.stdout.strip().splitlines()


if __name__ == "__main__":
    print(growth(40))
    print(predicted_growth(40))
    print(gotcha())
    print(broken_dict())
    print(ctypes_hack())
