import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import orderq as O  # noqa: E402


def test_exam_cpp_and_python(tmp_path):
    exe = tmp_path / "orderq_exam"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "orderq_exam.cpp"), "-o", str(exe)], check=True)
    for seed in range(5):
        ops = O.random_ops(3000, seed)
        want = O.run_ops(O.NaiveQueue(), ops)
        lines = [str(sum(op == "PUT" for op, *_ in ops))]
        for op, oid, x in ops:
            lines.append(f"{op} {oid}" + ("" if op == "QRY" else f" {-1 if x is None else x}"))
        for cmd in ([str(exe)], [sys.executable, str(HERE.parent / "code" / "orderq_exam.py")]):
            out = subprocess.run(cmd, input="\n".join(lines), capture_output=True, text=True, check=True).stdout.splitlines()
            assert [tuple(map(int, ln.split())) for ln in out] == [tuple(w) for w in want], cmd
