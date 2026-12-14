import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import tickerhash as T  # noqa: E402
import tickerhash_exam as X  # noqa: E402


def expected(ts):
    out = []
    for s in ts:
        if len(s) <= 8:
            out.append(f"{s} {T.pack8(s):016x} {s} {T.fnv1a64(s):016x}")
        else:
            out.append(f"{s} - - {T.fnv1a64(s):016x}")
    return out


def test_exam_cpp_and_python():
    ts = T.random_tickers(500, 7) + ["BRK.B", "A", "ZZZZZZZZ", "SPY240621C00500000", "ESZ4.CME.FUTURE"]
    want = expected(ts)
    exe = cpprun.compile_cpp(str(CODE / "tickerhash_exam.cpp"))
    assert cpprun.run(exe, "\n".join(ts) + "\n").strip().split("\n") == want
    py = subprocess.run([sys.executable, str(CODE / "tickerhash_exam.py")], input="\n".join(ts) + "\n", capture_output=True, text=True, check=True)
    assert py.stdout.strip().split("\n") == want
    assert X.fnv1a64("a") == 0xAF63DC4C8601EC8C and X.unpack8(X.pack8("AAPL")) == "AAPL"
