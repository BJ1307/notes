"""第 81 题的 Python 部分。

  parse_log(text)     把 C++ 程序 ctors 的输出切成 [(场景, [调用, …]), …]，方便做表和测试
  summarize(calls)    把一串调用压成 "default×1, move×1, destroy×1" 这样的摘要
  python_analog()     Python 里对应的事情是怎么发生的：赋值只是绑定名字，从不拷贝；拷贝要显式调用 copy 模块
  elision_logs(src)   用 -fno-elide-constructors 分别按 C++14 和 C++17 编译 elision.cpp，返回两份日志
"""
import copy
import re


def parse_log(text):
    scenes = []
    for line in text.splitlines():
        if line.startswith("== "):
            scenes.append((line[3:], []))
        elif line.strip() and scenes:
            scenes[-1][1].append(line.strip())
    return scenes


def kind(call):
    """一行调用的类型：default / from / copy / move / copy= / move= / destroy / 其他。"""
    m = re.match(r"(default|from int|copy=|move=|copy|move|destroy)(?=\s|$)", call)
    return m.group(1) if m else "other"


def summarize(calls):
    order, counts = [], {}
    for c in calls:
        k = kind(c)
        if k == "other":
            continue
        if k not in counts:
            order.append(k)
            counts[k] = 0
        counts[k] += 1
    return "，".join(f"{k}×{counts[k]}" for k in order) if order else "（没有构造任何对象）"


class Order:
    created = 0

    def __init__(self, px):
        Order.created += 1                     # 只有真的创建新对象时才会被调用
        self.px = px
        self.fills = []

    def __copy__(self):                       # copy.copy 会调用它；这里写成浅拷贝
        Order.created += 1
        new = Order.__new__(Order)
        new.px, new.fills = self.px, self.fills
        return new


def python_analog():
    out = []
    Order.created = 0
    a = Order(101.25)
    b = a                                     # 只是让 b 也指向同一个对象：不创建、不拷贝
    out.append(("b = a", Order.created, b is a))
    c = copy.copy(a)                          # 浅拷贝：新对象，但 fills 列表是共享的
    out.append(("c = copy.copy(a)", Order.created, c is a))
    a.fills.append(100)
    out.append(("a.fills.append(100) 之后 c.fills", list(c.fills), c.fills is a.fills))
    d = copy.deepcopy(a)                      # 深拷贝：连 fills 一起复制
    a.fills.append(200)
    out.append(("deepcopy 之后再改 a，d.fills", list(d.fills), d.fills is a.fills))
    return out



def elision_logs(src, out_dir="/tmp"):
    """关掉可选的复制省略，对比两个标准：C++17 的纯右值初始化没有临时对象，关不掉。"""
    import subprocess
    logs = {}
    for std in ("c++14", "c++17"):
        exe = f"{out_dir}/elision_{std.replace('+', 'p')}"
        subprocess.run(["g++", f"-std={std}", "-O2", "-fno-elide-constructors", src, "-o", exe], check=True)
        logs[std] = subprocess.run([exe], capture_output=True, text=True, check=True).stdout
    return logs

if __name__ == "__main__":
    import subprocess
    import sys
    text = subprocess.run([sys.argv[1]], capture_output=True, text=True).stdout if len(sys.argv) > 1 else ""
    for scene, calls in parse_log(text):
        print(scene, "→", summarize(calls))
    for row in python_analog():
        print(row)
