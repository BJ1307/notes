"""第 64 题：Python 里的同一套概念——Python 的每个变量都像一个 shared_ptr。

  ownership   引用计数：多一个名字指向对象，计数 +1；最后一个引用消失，对象立即被释放（__del__ 被调用）
  cycle       循环引用：引用计数永远不会归零；Python 有一个额外的循环垃圾回收器来收拾，C++ 没有
  weak        weakref：只观察、不拥有，对象没了就得到 None——对应 C++ 的 weak_ptr
每个函数返回打印出来的行，测试里会检查。
"""
import gc
import sys
import weakref

LOG = []


def log(msg):
    LOG.append(msg)
    print(msg)


class Order:
    def __init__(self, oid):
        self.oid = oid
        self.other = None
        log(f"  + Order {oid} 构造")

    def __del__(self):
        log(f"  - Order {self.oid} 析构")


def ownership():
    """sys.getrefcount 会把"传给它的那个参数"也算一次，所以看到的数比直觉多 1。"""
    LOG.clear()
    a = Order(1)
    log(f"  只有 a：getrefcount = {sys.getrefcount(a)}（其中 1 次是 getrefcount 自己的参数）")
    b = a
    log(f"  b = a 之后：{sys.getrefcount(a)}")
    holders = [a, a, a]
    log(f"  放进一个 list 三次：{sys.getrefcount(a)}")
    del holders, b
    log(f"  删掉 list 和 b：{sys.getrefcount(a)}")
    log("  del a：最后一个引用消失，立即析构（像 shared_ptr 的计数归零）")
    del a
    return list(LOG)


def cycle(collect=True):
    """两个对象互相引用。关掉自动回收，看引用计数自己能不能释放它们。"""
    LOG.clear()
    gc.disable()
    a, b = Order(10), Order(11)
    a.other, b.other = b, a
    del a, b
    log("  del a, b 之后：两个对象互相引用，计数都还是 1，没有析构（这就是 C++ 里 shared_ptr 循环引用的泄漏）")
    if collect:
        gc.collect()
        log("  gc.collect() 之后：循环回收器找到了这两个互相引用、但外面已经没人用的对象并回收（C++ 没有这个回收器，只能靠 weak_ptr 避免）")
    gc.enable()
    return list(LOG)


def weak():
    """订单簿用弱引用登记策略：策略被删掉后，订单簿拿到的是 None，而不是一个悬空的对象。"""
    LOG.clear()
    strat = Order(20)
    listener = weakref.ref(strat)                 # 不增加引用计数
    log(f"  弱引用不算数：getrefcount = {sys.getrefcount(strat)}")
    log(f"  listener() 得到 Order {listener().oid}")
    del strat
    log(f"  策略删掉后 listener() 得到 {listener()}")
    return list(LOG)


if __name__ == "__main__":
    print("[1] 引用计数"); ownership()
    print("[2] 循环引用"); cycle()
    print("[3] 弱引用"); weak()
