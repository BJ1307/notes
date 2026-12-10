"""把重构出来的面试文件 original.cpp 一处一处地修，每修一处编译、运行一次，看会发生什么。

FIXES 里每一项是 (代号, 说明, [(原文, 改成), ...])，按面试里朋友修的顺序排列；
stage_source(k) = original.cpp 依次打上前 k 个修复。
with_jobs(src, triples) 把 main 里的测试任务换成自己写的（就是面试里"自己加测试"）。
build_and_run 用 AddressSanitizer + UBSan 编译运行，返回 (阶段, 编译器 / 运行输出)。
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = (HERE / "original.cpp").read_text(encoding="utf-8")

OP_TIME_ONLY = """bool operator<(const MachineState& a, const MachineState& b) {
    return a.next_free_time < b.next_free_time;
}
"""

OP_TIE_BREAK = """bool operator<(const MachineState& a, const MachineState& b) {
    if (a.next_free_time != b.next_free_time) {
        return a.next_free_time < b.next_free_time;
    }
    return a.machine.id < b.machine.id;
}
"""

FIXES = [
    ("comparator", "补上 MachineState 的比较规则（朋友的写法：只比下次空闲时间）",
     [("struct Assignment {", OP_TIME_ONLY + "\nstruct Assignment {")]),
    ("empty_check", "取 begin() 之前先检查集合是否为空；为空就先放一台机器进去",
     [("    for (const Job& job : jobs) {\n        auto it = states.begin();",
       "    for (const Job& job : jobs) {\n"
       "        if (states.empty()) {\n"
       "            states.insert(MachineState{job.start(), pool.create_machine()});\n"
       "        }\n"
       "        auto it = states.begin();")]),
    ("count", "机器总数改成打印 states.size()",
     [("    }\n\n    return result;\n}",
       "    }\n\n    result.machine_count = static_cast<int>(states.size());\n    return result;\n}")]),
    ("erase", "复用机器时，先删掉这台机器的旧状态",
     [("            machine = next_free_machine.machine;\n        }",
       "            machine = next_free_machine.machine;\n            states.erase(it);\n        }")]),
    ("tie_break", "比较规则在时间相同时再比机器编号（根据朋友的描述推断出的剩余错误）",
     [(OP_TIME_ONLY, OP_TIE_BREAK)]),
    ("sort", "先按开始时间排序再分配（原题是否保证输入有序不清楚）",
     [("#include <set>\n", "#include <algorithm>\n#include <set>\n"),
      ("    for (const Job& job : jobs) {",
       "    std::vector<Job> sorted_jobs = jobs;\n"
       "    std::sort(sorted_jobs.begin(), sorted_jobs.end(),\n"
       "              [](const Job& a, const Job& b) { return a.start() < b.start(); });\n\n"
       "    for (const Job& job : sorted_jobs) {")]),
]

# 一个容易踩的坑：先 erase 再读引用 next_free_machine（引用指向的节点已经被释放）
USE_AFTER_ERASE = ("            machine = next_free_machine.machine;\n        }",
                   "            states.erase(it);\n            machine = next_free_machine.machine;\n        }")


def apply(src, replacements):
    """逐条替换；每条原文必须恰好出现一次，否则说明重构文件和修复对不上。"""
    for old, new in replacements:
        assert src.count(old) == 1, f"patch target found {src.count(old)} times:\n{old}"
        src = src.replace(old, new)
    return src


def stage_source(k, src=ORIGINAL):
    """original.cpp 打上前 k 个修复。"""
    for _, _, reps in FIXES[:k]:
        src = apply(src, reps)
    return src


def with_jobs(src, triples):
    """把 main 里的 jobs 换成 [(id, start, duration), ...]。"""
    body = "".join(f"        Job({i}, {s}, {d}),\n" for i, s, d in triples)
    new, n = re.subn(r"    std::vector<Job> jobs = \{\n.*?    \};\n",
                     "    std::vector<Job> jobs = {\n" + body + "    };\n", src, flags=re.S)
    assert n == 1
    return new


SAN_FLAGS = ["-std=c++17", "-g", "-O0", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]


def build_and_run(src, name="stage", sanitize=True, flags=None):
    """编译 + 运行（默认打开 ASan + UBSan）。返回 dict(compiled, compile_errors, returncode, stdout, stderr)。"""
    if not shutil.which("g++"):
        raise RuntimeError("g++ not available")
    d = Path(tempfile.mkdtemp())
    cpp, exe = d / f"{name}.cpp", d / name
    cpp.write_text(src, encoding="utf-8")
    flags = flags or (SAN_FLAGS if sanitize else ["-std=c++17", "-O1"])
    c = subprocess.run(["g++", *flags, str(cpp), "-o", str(exe)], capture_output=True, text=True)
    if c.returncode != 0:
        return dict(compiled=False, compile_errors=c.stderr, returncode=None, stdout="", stderr="")
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:symbolize=1", UBSAN_OPTIONS="print_stacktrace=1")
    r = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=60)
    return dict(compiled=True, compile_errors="", returncode=r.returncode, stdout=r.stdout, stderr=r.stderr)


def parse_output(stdout):
    """把程序输出解析成 ([(任务编号, 机器编号), ...], 机器总数)。"""
    pairs = [tuple(map(int, m)) for m in re.findall(r"Job (-?\d+) -> Machine (-?\d+)", stdout)]
    tot = re.search(r"Total machines: (-?\d+)", stdout)
    return pairs, (int(tot.group(1)) if tot else None)


def first_compile_error(text):
    """从一大段编译错误里挑出最有用的三行：在哪个模板里出的错、它是被我们文件的哪一行引出来的、错误本身。"""
    lines = text.splitlines()
    inst = next((ln for ln in lines if "In instantiation of" in ln), None)
    here = next((ln for ln in lines if "required from here" in ln), None)
    err = next((ln for ln in lines if "error:" in ln), None)
    keep = [k for k in (inst, here, err) if k]
    out = []
    for k in keep:
        k = re.sub(r"/usr/include/c\+\+/\d+/", "", k)
        k = re.sub(r"/tmp/[^ :]+/(stage[^ :]*\.cpp)", r"\1", k)
        out.append(k)
    return out


def asan_summary(stderr):
    """ASan 报告里最关键的几行：错误类型、读了几个字节、出错的源代码行（以及释放、分配的位置）、越界的是哪个变量。"""
    keep, want = [], False
    for ln in stderr.splitlines():
        s = ln.strip()
        if ("ERROR: AddressSanitizer" in s or s.startswith("READ of size") or s.startswith("WRITE of size")
                or "freed by thread" in s or "previously allocated by" in s):
            keep.append(s)
            want = not s.startswith("ERROR")           # 这几行后面紧跟的调用栈里，取第一个属于 allocate 的帧
        elif want and re.match(r"#\d+ .* in allocate\(", s):
            keep.append(s)
            want = False
        elif "overflows this variable" in s or "SUMMARY:" in s:
            keep.append(s)
    out = []
    for k in keep:
        k = re.sub(r"0x[0-9a-f]+", "0x…", k)
        k = re.sub(r"==\d+==", "", k)
        k = re.sub(r"/tmp/[^ :]+/(stage[^ :]*\.cpp)", r"\1", k)
        k = k.replace("allocate(std::vector<Job, std::allocator<Job> > const&)", "allocate(...)")
        out.append(k)
    return out
