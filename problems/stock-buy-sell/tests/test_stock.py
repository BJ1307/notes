import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import stock as S  # noqa: E402


def test_examples():
    assert S.one_transaction([7, 1, 5, 3, 6, 4]) == (5, 1, 4)
    assert S.one_transaction([7, 6, 4, 3, 1])[0] == 0
    assert S.unlimited([7, 1, 5, 3, 6, 4])[0] == 7 and S.unlimited([1, 2, 3, 4, 5])[0] == 4
    assert S.with_fee([1, 3, 2, 8, 4, 9], 2) == 8
    assert S.max_drawdown([1, 5, 2, 6, 3, 7])[0] == 3


def test_random_against_brute_and_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "stock.cpp"))
    r = random.Random(0)
    for _ in range(300):
        n = r.randint(1, 11)
        p = [r.randint(1, 20) for _ in range(n)]
        assert S.one_transaction(p)[0] == S.one_transaction_brute(p)
        assert S.unlimited(p)[0] == S.unlimited_brute(p) == S.with_fee(p, 0)
        fee = r.randint(0, 3)
        out = cpprun.run(exe, f"{n} {fee}\n" + " ".join(map(str, p)) + "\n").split()
        assert float(out[1]) == S.one_transaction(p)[0] and float(out[3]) == S.unlimited(p)[0]
        assert abs(float(out[5]) - S.with_fee(p, fee)) < 1e-9 and abs(float(out[7]) - S.max_drawdown(p)[0]) < 1e-9
