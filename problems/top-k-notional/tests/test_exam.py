"""考场版的三个程序（C++ 两遍、C++ 流式、Python 两遍）在随机数据上都和暴力做法一致。"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import topk as T  # noqa: E402


def _cases():
    cases = [(T.EXAMPLE, k) for k in (0, 1, 2, 3, 10)] + [([], 3)]
    cases += [(T.random_events(n, u, seed, max_price=6, max_volume=4), k)
              for seed, (n, u) in enumerate(((50, 8), (300, 40), (1000, 120)) * 4) for k in (1, 5, 37)]
    big = [T.TradingEvent("BIG", 2_000_000_000, 2_000_000_000), T.TradingEvent("SMALL", 1, 1)]   # 乘积超过 int 的范围
    cases.append((big, 1))
    return cases


def _run(cmd, ev, k):
    inp = f"{len(ev)} {k}\n" + "\n".join(f"{e.ticker} {e.price} {e.volume}" for e in ev) + "\n"
    out = subprocess.run(cmd, input=inp, capture_output=True, text=True, check=True).stdout.split()
    return [T.TradingEvent(out[i], int(out[i + 1]), int(out[i + 2])) for i in range(0, len(out), 3)]


def test_exam_programs_match_brute(tmp_path):
    exes = []
    for name in ("topk_exam", "topk_stream_exam"):
        exe = tmp_path / name
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / f"{name}.cpp"), "-o", str(exe)], check=True)
        exes.append([str(exe)])
    exes.append([sys.executable, str(HERE.parent / "code" / "topk_exam.py")])
    for ev, k in _cases():
        ref = T.topk_brute(ev, k)
        for cmd in exes:
            assert _run(cmd, ev, k) == ref, (cmd, k)
