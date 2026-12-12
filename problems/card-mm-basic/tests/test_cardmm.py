import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cardmm as C  # noqa: E402
import cpprun  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("exam_card_mm_basic", str(HERE.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 按路径加载，避免和其他题的 exam.py 同名


def test_closed_forms_match_enumeration():
    st = C.stats([])
    for k, v in (("X1 总点数", exam.X1), ("X2 红牌点数", exam.X2), ("X3 24/方块数", exam.X3), ("X4 梅花最小点数", exam.X4), ("X5 5^红牌数", exam.X5)):
        assert abs(st[k][0] - float(v)) < 1e-9
    var1 = 4 * 8.25 * 36 / 39; var2 = 4 * 11.6875 * 36 / 39                # 无放回抽样的方差公式
    assert abs(st["X1 总点数"][1] ** 2 - var1) < 1e-9 and abs(st["X2 红牌点数"][1] ** 2 - var2) < 1e-9
    assert float(sum(exam.tail)) == 3913 / 800


def test_cpp_agrees_with_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cardmm.cpp"))
    for known, args in (([], []), ([C.parse("8♦"), C.parse("3♣")], ["8d", "3c"])):
        out = subprocess.run([str(exe), *args], capture_output=True, text=True, check=True).stdout.split()
        st = list(C.stats(known).values())
        for i in range(5):
            assert abs(float(out[3 * i + 1]) - st[i][0]) < 1e-3 and abs(float(out[3 * i + 2]) - st[i][1]) < 1e-3


def test_next_card_split_and_mock():
    sp = C.next_card_split([], {"X2 红牌点数": 1}, {"X2 红牌点数": 11})
    assert abs(sp["P红"] - 0.5) < 1e-12 and abs((sp["红"] + sp["黑"]) / 2 - sp["均值"]) < 1e-9
    log, final, price, pos, tp, bp = C.mock()
    assert final == {"X1 总点数": 27, "X2 红牌点数": 18, "X3 24/方块数": 24.0, "X4 梅花最小点数": 3, "X5 5^红牌数": 25}
    assert abs(sum(tp.values()) - 52.5) < 1e-9
