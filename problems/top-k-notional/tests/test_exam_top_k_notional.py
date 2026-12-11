import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import topk as T  # noqa: E402


def test_two_pass_exam_cpp(tmp_path):
    exe = tmp_path / "exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "exam.cpp"), "-o", str(exe)], check=True)
    cases = [(T.EXAMPLE, k) for k in (0, 1, 2, 3, 10)] + [([], 3)]
    cases += [(T.random_events(n, u, seed, max_price=6, max_volume=4), k) for seed, (n, u) in enumerate(((50, 8), (300, 40), (1000, 120)) * 4) for k in (1, 5, 37)]
    big = [T.TradingEvent("BIG", 2_000_000_000, 2_000_000_000), T.TradingEvent("SMALL", 1, 1)]   # 乘积超过 int 的范围
    cases.append((big, 1))
    for ev, k in cases:
        inp = f"{len(ev)} {k}\n" + "\n".join(f"{e.ticker} {e.price} {e.volume}" for e in ev)
        out = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.split()
        got = [T.TradingEvent(out[i], int(out[i + 1]), int(out[i + 2])) for i in range(0, len(out), 3)]
        assert got == T.topk_brute(ev, k)
