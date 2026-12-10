"""变异测试：把 lab.cpp 改坏一处，编译运行，看哪些测试能抓到。

MUTANTS 里每一项是 (代号, 一句话说明, [(原文, 改成), ...])。
run_mutant(key, mode) 用三种方式编译：
  "plain"  ：g++ -O2，和平时一样
  "san"    ：AddressSanitizer + UBSan
  "debug"  ：libstdc++ 调试模式 -D_GLIBCXX_DEBUG
返回 dict(compiled, returncode, lines（每个测试的结果）, error（崩溃或检查工具报的第一条错误）)。
"""
import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = (HERE / "lab.cpp").read_text(encoding="utf-8")

TIE = "    return a.m < b.m;\n"
COND = "        if (s.empty() || s.begin()->t > j.start) {"
READ = "            m = s.begin()->m;\n            s.erase(s.begin());\n"
SORT = """    std::sort(jobs.begin(), jobs.end(),
              [](const Job& a, const Job& b) { return a.start < b.start; });
"""

MUTANTS = [
    ("tie_missing", "比较规则只比时间（朋友的写法，第 5 个错误）",
     [("    if (a.t != b.t) return a.t < b.t;\n" + TIE, "    return a.t < b.t;\n")]),
    ("le_comparator", "比较规则写成 <=（想让相同时间也能插进去）",
     [("    if (a.t != b.t) return a.t < b.t;\n" + TIE, "    return a.t <= b.t;\n")]),
    ("cond_ge", "复用条件写反了端点：空闲时刻 >= 开始就新开",
     [(COND, "        if (s.empty() || s.begin()->t >= j.start) {")]),
    ("end_from_free", "结束时刻算成\"机器空闲时刻 + 时长\"，忘了任务有固定开始时间",
     [(READ, "            begin_at = s.begin()->t;\n" + READ)]),
    ("no_erase", "复用时没删旧状态（第 4 个错误）",
     [(READ, "            m = s.begin()->m;\n")]),
    ("erase_wrong_key", "想删旧状态，但用错了键：按\"任务开始时刻\"去删",
     [(READ, "            m = s.begin()->m;\n            s.erase(State{j.start, m});\n")]),
    ("use_after_erase", "先 erase 再通过引用读机器编号（悬空引用）",
     [(READ, "            const State& top = *s.begin();\n            s.erase(s.begin());\n            m = top.m;\n")]),
    ("no_empty_check", "去掉判空（第 2 个错误）",
     [(COND, "        if (s.begin()->t > j.start) {")]),
    ("count_zero", "机器数不更新，直接返回 0（第 3 个错误）",
     [("    int count = static_cast<int>(s.size());", "    int count = 0;")]),
    ("no_sort", "没按开始时间排序（可能的第 6 个错误）",
     [(SORT, "")]),
    ("sort_by_end", "排序按结束时间（和区间调度那道题记混了）",
     [("return a.start < b.start; }", "return a.end() < b.end(); }")]),
    ("sort_le", "排序的比较写成 <=",
     [("return a.start < b.start; }", "return a.start <= b.start; }")]),
    ("int_time", "时间用 int 存，相加溢出",
     [("using Time = std::int64_t;", "using Time = int;")]),
    ("const_cast_update", "不删不插，用 const_cast 直接改集合里元素的时间",
     [(READ, "            m = s.begin()->m;\n            const_cast<State&>(*s.begin()).t = j.start + j.duration;\n            machine_of[j.id] = m;\n            continue;\n")]),
]

FLAGS = {
    "plain": ["-std=c++17", "-O2"],
    "san": ["-std=c++17", "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"],
    "debug": ["-std=c++17", "-O1", "-g", "-D_GLIBCXX_DEBUG"],
}


def source(key):
    src = LAB
    if key is None:
        return src
    for k, _, reps in MUTANTS:
        if k == key:
            for old, new in reps:
                assert src.count(old) == 1, (key, old)
                src = src.replace(old, new)
            return src
    raise KeyError(key)


def first_error(stderr):
    for ln in stderr.splitlines():
        s = ln.strip()
        m = re.search(r"ERROR: AddressSanitizer: ([\w-]+)", s)
        if m:
            return "ASan: " + m.group(1)
        if "runtime error:" in s:
            return "UBSan: " + s.split("runtime error:")[1].strip()[:100]
        if s.startswith("Error:"):
            return "调试模式: " + s[len("Error:"):].strip().split(", assert")[0][:80]
    return ""


def run_mutant(key, mode="plain"):
    d = Path(tempfile.mkdtemp())
    (d / "lab.cpp").write_text(source(key), encoding="utf-8")
    c = subprocess.run(["g++", *FLAGS[mode], str(d / "lab.cpp"), "-o", str(d / "lab")], capture_output=True, text=True)
    if c.returncode:
        return dict(compiled=False, returncode=None, lines={}, error=c.stderr)
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
               UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=0")
    try:
        r = subprocess.run([str(d / "lab")], capture_output=True, text=True, env=env, timeout=10)
    except subprocess.TimeoutExpired:
        return dict(compiled=True, returncode="timeout", lines={}, error="卡死（10 秒没结束）")
    lines = {}
    for ln in r.stdout.splitlines():
        a, b = ln.split(maxsplit=1)
        lines[a] = b
    return dict(compiled=True, returncode=r.returncode, lines=lines, error=first_error(r.stderr))


def summarize(res):
    """一句话概括一次运行：哪些固定测试错了、随机错了几组、有没有崩溃或检查工具报错。"""
    if not res["compiled"]:
        return "编译失败"
    wrong = [k for k, v in res["lines"].items() if k != "random" and v != "ok"]
    rnd = res["lines"].get("random")
    parts = []
    if wrong:
        parts.append("错：" + "、".join(wrong))
    if rnd and not rnd.startswith("0/"):
        parts.append(f"随机错 {rnd}")
    if res["error"]:
        parts.append(res["error"])
    elif res["returncode"] == -11:
        parts.append("崩溃（段错误）")
    elif res["returncode"] not in (0, None):
        parts.append(f"异常退出（{res['returncode']}）")
    return "；".join(parts) if parts else "全部通过"
