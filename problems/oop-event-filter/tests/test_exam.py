import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import eventfilter as E  # noqa: E402
import eventfilter_exam as X  # noqa: E402


def as_input(orders, th, n, k, repeat):
    return f"{th} {n} {k} {int(repeat)}\n" + "\n".join(f"{o.id} {o.symbol} {o.side} {o.price} {o.qty}" for o in orders) + "\n"


def test_hand_example_with_test_sink():
    PX = [101, 99, 100, 102, 98, 103, 104, 97, 95, 99, 101, 100]
    SIDE = "SBSBBSBBSBBB"
    orders = [X.Order(i + 1, "AAPL", SIDE[i], float(PX[i]), 100) for i in range(12)]
    sink = X.TestSink()
    X.process(orders, X.CountThenTake(100, 5, 3), sink)
    assert sink.ids == [8, 10, 11]


def test_exam_cpp_and_python_match_reference():
    exe = cpprun.compile_cpp(str(CODE / "eventfilter_exam.cpp"))
    for seed in range(8):
        orders = E.random_orders(400, seed, 1)
        for th, n, k, rep in [(100, 5, 3, False), (100, 5, 3, True), (101, 3, 2, True)]:
            txt = as_input(orders, th, n, k, rep)
            want = E.reference(orders, th, n, k, rep)
            assert [int(x) for x in cpprun.run(exe, txt).split()] == want
            if seed < 2:
                py = subprocess.run([sys.executable, str(CODE / "eventfilter_exam.py")], input=txt, capture_output=True, text=True, check=True)
                assert [int(x) for x in py.stdout.split()] == want
