import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import stock as S  # noqa: E402
import stock_exam as E  # noqa: E402


def test_examples():
    assert (E.max_profit_1([7, 1, 5, 3, 6, 4]), E.max_profit_2([7, 1, 5, 3, 6, 4])) == (5, 7)
    assert E.max_profit_1([7, 6, 4, 3, 1]) == 0 and E.max_profit_2([1, 2, 3, 4, 5]) == 4
    assert S.with_fee([1, 3, 2, 8, 4, 9], 2) == 8
    assert S.at_most_k([3, 3, 5, 0, 0, 3, 1, 4], 2) == 6
    assert S.max_drawdown([100, 110, 90, 120, 80])[0] == 40


def test_exam_cpp_python_brute():
    exe = cpprun.compile_cpp(str(CODE / "stock_exam.cpp"))
    r = random.Random(0)
    for i in range(300):
        p = [r.randint(1, 20) for _ in range(r.randint(0, 11))]
        txt = f"{len(p)}\n" + " ".join(map(str, p)) + "\n"
        ref = [S.one_transaction_brute(p), S.unlimited_brute(p)]
        assert [E.max_profit_1(p), E.max_profit_2(p)] == ref
        assert [int(x) for x in cpprun.run(exe, txt).split()] == ref
        if i < 10:
            out = subprocess.run([sys.executable, str(CODE / "stock_exam.py")], input=txt, capture_output=True, text=True, check=True)
            assert [int(x) for x in out.stdout.split()] == ref


def test_extensions_against_brute():
    exe = cpprun.compile_cpp(str(CODE / "stock.cpp"))
    r = random.Random(1)
    for _ in range(300):
        p = [r.randint(1, 20) for _ in range(r.randint(1, 10))]
        fee, k = r.randint(0, 4), r.randint(1, 3)
        assert S.with_fee(p, fee) == S.with_fee_brute(p, fee)
        assert S.at_most_k(p, k) == S.at_most_k_brute(p, k)
        assert S.max_drawdown(p)[0] == S.max_drawdown_brute(p)
        out = cpprun.run(exe, f"{len(p)} {fee}\n" + " ".join(map(str, p)) + "\n").split()
        assert float(out[1]) == E.max_profit_1(p) and float(out[3]) == E.max_profit_2(p)
        assert abs(float(out[5]) - S.with_fee(p, fee)) < 1e-9 and abs(float(out[7]) - S.max_drawdown(p)[0]) < 1e-9
