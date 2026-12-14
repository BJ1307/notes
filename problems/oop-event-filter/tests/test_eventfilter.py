import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import eventfilter as E  # noqa: E402

PX = [101, 99, 100, 102, 98, 103, 104, 97, 95, 99, 101, 100]
SIDE = "SBSBBSBBSBBB"
HAND = [E.Order(i + 1, "AAPL", SIDE[i], float(PX[i]), 100, 1000 + i) for i in range(12)]


def ids(stage, orders):
    sink = E.RecordingSink()
    E.run(E.ListSource(orders), stage, sink)
    return [o.id for o in sink.out]


def test_hand_example_and_composition():
    assert ids(E.the_rule(), HAND) == [8, 10, 11] == E.reference(HAND)
    # 组合出别的规则：看到 2 个卖单之后，输出接下来 2 个价格 ≥ 100 的买单
    rule = E.Sequence([E.WaitFor(E.SideIs("S"), 2), E.TakeNext(E.AllOf(E.SideIs("B"), E.PriceAtLeast(100)), 2)])
    assert ids(rule, HAND) == [4, 7]


def test_random_against_reference():
    for seed in range(20):
        orders = E.random_orders(300, seed, 1)
        assert ids(E.the_rule(), orders) == E.reference(orders)
        assert ids(E.the_rule(repeat=True), orders) == E.reference(orders, repeat=True)
        assert ids(E.the_rule(repeat=True, px=101, n=3, k=2), orders) == E.reference(orders, 101, 3, 2, True)
    big = E.random_orders(3000, 99, 5)
    got = sorted(ids(E.PerSymbol(lambda: E.the_rule(repeat=True)), big))
    ref = sorted(sum((E.reference([o for o in big if o.symbol == s], repeat=True) for s in E.SYMBOLS[:5]), []))
    assert got == ref
    sink = E.RecordingSink()
    E.run(E.StreamSource(E.to_lines(big)), E.the_rule(), sink)
    assert [o.id for o in sink.out] == E.reference(big)


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "eventfilter.cpp"))
    assert subprocess.run([exe], input="selftest\n", capture_output=True, text=True).returncode == 0
    orders = E.random_orders(3000, 7, 4)
    lines = "\n".join(E.to_lines(orders)) + "\n"
    for mode, stage in [("once", E.the_rule()), ("repeat", E.the_rule(repeat=True)),
                        ("per_symbol", E.PerSymbol(lambda: E.the_rule(repeat=True)))]:
        out = cpprun.run(exe, mode + "\n" + lines).split("\n")[0].split()[1:]
        assert [int(x) for x in out] == ids(stage, orders)
    b = cpprun.run(exe, "bench 200000\n").split()
    assert b[1] == "1"


def test_time_window():
    for seed in range(20):
        orders = E.random_orders(300, seed, 1)
        for n, w in [(5, 50), (3, 20), (4, 100)]:
            rule = E.Sequence([E.WaitForWithin(E.PriceAtLeast(100), n, w), E.TakeNext(E.SideIs("B"), 3)])
            assert ids(rule, orders) == E.reference_window(orders, 100, n, w, 3)


def test_vptr_and_slicing():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "vptr.cpp"))
    d = dict(line.split() for line in cpprun.run(exe, "").strip().split("\n"))
    assert d["sizeof(Plain)"] == "4" and d["sizeof(Base)"] == "16" and d["sizeof(Derived)"] == "16"
    assert d["by_ref"] == "Derived" and d["by_value"] == "Base"
