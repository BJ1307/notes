import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import topk as T  # noqa: E402


def _cpp_input(ev, K):
    return f"solve {len(ev)} {K}\n" + "".join(f"{e.ticker} {e.price} {e.volume}\n" for e in ev)


def _parse(out):
    return [(t, int(p), int(v)) for t, p, v, _ in (ln.split() for ln in out.strip().split("\n") if ln)]


def test_example_and_edges():
    r = T.topk_streaming(T.EXAMPLE, 3)
    assert [(e.ticker, T.notional(e)) for e in r] == [("a", 10000), ("e", 160), ("c", 155)]
    assert T.topk_streaming([], 3) == [] and T.topk_streaming(T.EXAMPLE, 0) == []
    assert len(T.topk_streaming(T.EXAMPLE, 100)) == len({e.ticker for e in T.EXAMPLE})
    assert T.int32_product(2_000_000_000, 2_000_000_000) < 0


def test_random_against_brute():
    for seed in range(400):
        ev = T.random_events(150, 25, seed, 15, 8)
        for K in (1, 2, 5, 25, 40):
            ref = T.topk_brute(ev, K)
            assert T.topk_two_pass(ev, K) == ref and T.topk_streaming(ev, K) == ref


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "topk.cpp"))
    for seed in range(40):
        ev = T.random_events(120, 20, 1000 + seed, 15, 8)
        for K in (0, 1, 4, 20, 30):
            out = cpprun.run(exe, _cpp_input(ev, K))
            ref = [(e.ticker, e.price, e.volume) for e in T.topk_brute(ev, K)]
            assert (_parse(out) if out.strip() else []) == ref
    out = cpprun.run(exe, "solve 2 2\nX 2000000000 2000000000\nY 3 4\n")
    assert out.split("\n")[0].endswith("4000000000000000000")
    assert "same yes" in cpprun.run(exe, "bench 200000 20000 10 1\n")
