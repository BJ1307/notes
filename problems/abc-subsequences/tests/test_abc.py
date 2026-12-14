"""第 34 题：四种方法和暴力一致；任意模式串的 DP；分段合并；C++ 与 Python 一致；最大值公式。"""
import random
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import abc_count as A  # noqa: E402


def rand_str(rng, n, alphabet="abcd"):
    return "".join(rng.choice(alphabet) for _ in range(n))


def test_all_methods_agree_with_brute():
    rng = random.Random(1)
    for _ in range(400):
        s = rand_str(rng, rng.randint(0, 25))
        b = A.brute(s)
        assert A.by_middle(s) == A.by_middle_two_pass(s) == A.counters(s) == A.count_pattern(s, "abc") == b


def test_count_pattern_general_and_wrong_order():
    rng = random.Random(2)
    from itertools import combinations
    for _ in range(300):
        s = rand_str(rng, rng.randint(0, 12), "ab")
        t = rand_str(rng, rng.randint(1, 3), "ab")
        brute = sum(1 for idx in combinations(range(len(s)), len(t)) if "".join(s[i] for i in idx) == t)
        assert A.count_pattern(s, t) == brute
    assert A.count_pattern("aaa", "aa") == 3 and A.count_pattern_wrong_order("aaa", "aa") == 6


def test_merge_is_associative_and_correct():
    rng = random.Random(3)
    for _ in range(200):
        s = rand_str(rng, rng.randint(0, 40))
        cuts = sorted(rng.sample(range(len(s) + 1), k=min(3, len(s) + 1)))
        pieces = [s[i:j] for i, j in zip([0] + cuts, cuts + [len(s)])]
        acc = A.summarize("")
        for p in pieces:
            acc = A.merge(acc, A.summarize(p))
        assert acc == A.summarize(s) and acc[-1] == A.brute(s) if len(s) <= 25 else acc == A.summarize(s)


def test_max_count_is_the_maximum():
    for n in range(0, 10):
        best = max((A.counters("".join(w)) for w in product("abc", repeat=n)), default=0)
        assert best == A.max_count(n)


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "abc.cpp")
    rng = random.Random(4)
    for _ in range(150):
        s = rand_str(rng, rng.randint(1, 60))
        out = dict(line.split() for line in cpprun.run(exe, f"all {s}\n").strip().splitlines())
        want = A.counters(s)
        assert all(int(out[k]) == want for k in ("brute", "by_middle", "by_middle_two_pass", "counters"))
    s = rand_str(rng, 5000)
    out = cpprun.run(exe, "stream\n" + "\n".join(s[i:i + 70] for i in range(0, len(s), 70)) + "\n")
    assert out.split() == ["chars", "5000", "abc", str(A.counters(s))]
    line = cpprun.run(exe, "maxcase 2700000\n")
    assert "exact 19683000000000000000" in line and "WRAPPED" in line


def test_question_mark_recurrence():
    import itertools

    def q(s):
        W, a, ab, abc = 1, 0, 0, 0
        for ch in s:
            if ch == "a": a += W
            elif ch == "b": ab += a
            elif ch == "c": abc += ab
            elif ch == "?": abc, ab, a, W = 3 * abc + ab, 3 * ab + a, 3 * a + W, 3 * W
        return abc
    rng = random.Random(0)
    for _ in range(300):
        s = "".join(rng.choice("abc?") for _ in range(rng.randint(0, 7)))
        idx = [i for i, c in enumerate(s) if c == "?"]
        tot = 0
        for rep in itertools.product("abc", repeat=len(idx)):
            t = list(s)
            for i, r in zip(idx, rep):
                t[i] = r
            tot += A.counters("".join(t))
        assert tot == q(s)
    assert q("ac?b?c") == 24


def test_exam_python_and_cpp():
    import abc_exam as E
    rng = random.Random(21)
    strs = [rand_str(rng, rng.randint(0, 40)) for _ in range(200)]
    strs = [s for s in strs if s]
    for s in strs:
        assert E.count_abc(s) == A.brute(s)
    exe = cpprun.compile_cpp(Path(__file__).resolve().parent.parent / "code" / "abc_exam.cpp")
    out = cpprun.run(exe, "\n".join(strs) + "\n").splitlines()
    assert [line.split() for line in out] == [[s, str(A.brute(s))] for s in strs]


def test_power_subsequence_recurrence():
    from itertools import combinations
    rng = random.Random(4)
    for _ in range(200):
        s = rand_str(rng, rng.randint(0, 9))
        a = b = c = 0
        for ch in s:
            if ch == "a": a = 2 * a + 1
            elif ch == "b": b = 2 * b + a
            elif ch == "c": c = 2 * c + b
        brute = 0
        for r in range(3, len(s) + 1):
            for idx in combinations(range(len(s)), r):
                t = "".join(s[i] for i in idx)
                i1 = len(t) - len(t.lstrip("a")); rest = t[i1:]
                i2 = len(rest) - len(rest.lstrip("b")); rest2 = rest[i2:]
                if i1 >= 1 and i2 >= 1 and rest2 and set(rest2) == {"c"}:
                    brute += 1
        assert c == brute
