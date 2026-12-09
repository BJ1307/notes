"""测试里编译、运行 C++ 的小工具。"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest


def compile_cpp(src):
    """用 g++ -std=c++17 -O2 -Wall -Wextra -Werror 编译，返回可执行文件路径；没有 g++ 时跳过测试。"""
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    out = Path(tempfile.mkdtemp()) / Path(src).stem
    r = subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def run(binary, stdin=""):
    return subprocess.run([str(binary)], input=stdin, capture_output=True, text=True, check=True).stdout
