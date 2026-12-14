import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import fib_doubling as DB  # noqa: E402
import fib_exam as E  # noqa: E402
import fibfast as FF  # noqa: E402


def test_all_methods_agree():
    for n in range(400):
        f = FF.fib_loop(n)
        assert E.fib(n) == DB.fib(n) == FF.fib_matrix(n) == f


def test_phi_power_identity():
    for n in range(1, 60):
        res = (1, 0)
        for _ in range(n):
            res = E.mul(res, (0, 1))
        assert res == (FF.fib_loop(n - 1), FF.fib_loop(n))


def test_binet_and_counts():
    assert FF.first_binet_failure() == 71
    assert FF.mul_count(10) == 6
    assert FF.phi_power_trace(10)[-1][3] == (34, 55)
    assert FF.fib_mod(10 ** 5, 10 ** 9 + 7) == FF.fib_loop(10 ** 5) % (10 ** 9 + 7)


def test_naive_recursion_and_binet_limits():
    import fibrec as RC
    assert all(RC.naive_calls(n) == RC.naive_calls_direct(n)[1] == 2 * RC.fib(n + 1) - 1 for n in range(18))
    assert all(2 ** (n // 2) <= RC.naive_calls(n) <= 2 ** (n + 1) - 1 for n in range(60))
    assert RC.binet_overflow_n() == 1475 and RC.bits_needed(78) == 53
