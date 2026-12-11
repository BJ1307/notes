import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import ctorlog as L  # noqa: E402


def scenes():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "ctors.cpp"))
    return {s: L.summarize(c) for s, c in L.parse_log(cpprun.run(exe, ""))}


def find(d, prefix):
    return next(v for k, v in d.items() if k.startswith(prefix))


def test_which_constructor():
    d = scenes()
    assert find(d, "Tracer b = a;") == "copy×1"
    assert find(d, "Tracer e = std::move(a);") == "move×1"
    assert find(d, "b = c;") == "copy=×1"
    assert find(d, "b = Tracer{};") == "default×1，move=×1，destroy×1"
    assert find(d, "const Tracer k;") == "default×1，copy×1"          # const 的 std::move 退化成拷贝
    assert find(d, "Tracer p = make_prvalue();") == "default×1"      # C++17 保证省略
    assert find(d, "Tracer q = make_named();") == "default×1"        # NRVO
    assert find(d, "Tracer r = make_moved();") == "default×1，move×1，destroy×1"
    assert find(d, "auto s = Tracer{};") == "default×1"
    assert find(d, "take_by_ref(q);") == "（没有构造任何对象）"
    assert find(d, "v.push_back(Tracer{});") == "default×1，move×1，destroy×1"
    assert find(d, "v.emplace_back();") == "default×1"
    assert find(d, "v.push_back(Tracer{}) when full").startswith("default×1，move×5")
    assert find(d, "vector growth when move ctor is NOT noexcept") == "copy×2"


def test_cpp17_demo_and_bench():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cpp17.cpp"))
    out = cpprun.run(exe, "")
    assert "'abc' -> nullopt" in out and "try_emplace inserted=0 value=100" in out and "sum_all(1, 2, 3, 4) = 10" in out
    import subprocess
    b = subprocess.run([exe, "bench", "100000"], capture_output=True, text=True).stdout.split()
    d = dict(zip(b[0::2], b[1::2]))
    assert d["sum_equal"] == "1"


def test_python_analog():
    rows = L.python_analog()
    assert rows[0][1:] == (1, True) and rows[1][1:] == (2, False)
    assert rows[2][1:] == ([100], True) and rows[3][1:] == ([100], False)
