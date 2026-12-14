import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import aba  # noqa: E402
import cpprun  # noqa: E402
import mpmc_sim  # noqa: E402
import spsc_exam  # noqa: E402


def test_exam_cpp_and_python_agree():
    out = cpprun.run(cpprun.compile_cpp(str(HERE.parent / "code" / "spsc_exam.cpp")), "").strip().split("\n")
    pushed, got = spsc_exam.demo()
    assert pushed == 6 and got == list(range(3, 11))
    assert out[0] == f"放 5 个、取 3 个之后再放 7 个：成功 {pushed} 个（容量 8，满了）"
    assert out[1] == f"全部取出 {len(got)} 个：" + "".join(f"{x} " for x in got)
    assert out[2].endswith("是")


def test_python_queue_random_vs_deque():
    from collections import deque
    rng = random.Random(1)
    q, ref, nxt = spsc_exam.SpscQueue(8), deque(), 0
    for _ in range(20000):
        if rng.random() < 0.5:
            ok = q.push(nxt)
            assert ok == (len(ref) < 8)
            if ok:
                ref.append(nxt)
            nxt += 1
        else:
            v = q.pop()
            assert v == (ref.popleft() if ref else None)


def test_aba_simulation():
    log, bad = aba.aba_scenario(tagged=False)
    assert bad and "成功" in log[4]
    log, bad = aba.aba_scenario(tagged=True)
    assert not bad and "失败" in log[4]


def test_tagged_stack_and_aba_in_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "tagged_stack.cpp"))
    assert "nodes_back 64 of 64 distinct yes conflicts 0" in cpprun.run(exe, "300000 2 1\n")
    bad = cpprun.run(exe, "300000 2 0\n")
    assert "conflicts 0 " not in bad


def test_mpmc_trace_and_stress():
    rows = mpmc_sim.trace()
    assert "空" in rows[4][5] and "满" in rows[-1][5]
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "queue_bench.cpp"))
    out = cpprun.run(exe, "stress 100000 2 2\n")
    assert "items 200000 exactly_once 200000 order_errors 0" in out
