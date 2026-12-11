"""只跑改动过的题的测试。

用法：python3 tools/test_changed.py [基准提交，默认 HEAD]
- 找出相对基准提交改动过（含未提交、未跟踪）的文件；
- 改到 problems/<题>/ 的，只跑这些题的 tests/（连慢测试一起跑）；
- 改到 shared/、conftest.py、pytest.ini 的，跑全站（跳过慢测试）。
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def changed(base):
    out = subprocess.run(["git", "diff", "--name-only", base], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    out += subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    return sorted(set(out))


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
    files = changed(base)
    if any(f.startswith("shared/") or f in ("conftest.py", "pytest.ini") for f in files):
        args = ["problems"]
    else:
        pages = sorted({Path(*Path(f).parts[:2]) for f in files if f.startswith("problems/") and len(Path(f).parts) > 2})
        args = [str(p / "tests") for p in pages if (ROOT / p / "tests").is_dir()]
        if not args:
            print("没有改动过的题需要测试")
            return 0
        args.append("--all")
    print("pytest", " ".join(args))
    return subprocess.run([sys.executable, "-m", "pytest", "-q", *args], cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
