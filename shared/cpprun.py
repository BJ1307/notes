"""测试和网页里编译、运行 C++ 的小工具。

编译结果按“源文件内容 + 它用 #include "..." 引入的本地文件内容 + 编译器版本 + 编译选项”做哈希缓存：
内容没变就直接用上次的可执行文件，不再重新编译（缓存目录默认在系统临时目录下的 notes-cpp-cache，
可用环境变量 NOTES_CPP_CACHE 改；删掉这个目录就会全部重新编译）。
"""
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror"]
CACHE = Path(os.environ.get("NOTES_CPP_CACHE", Path(tempfile.gettempdir()) / "notes-cpp-cache"))
_GXX = None


def _gxx_version():
    global _GXX
    if _GXX is None:
        _GXX = subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout
    return _GXX


def _sources(path, seen):
    """收集 path 以及它（递归地）用 #include "..." 引入的本地文件的内容。"""
    path = Path(path).resolve()
    if path in seen or not path.exists():
        return
    seen[path] = path.read_bytes()
    for inc in re.findall(rb'#include\s+"([^"]+)"', seen[path]):
        _sources(path.parent / inc.decode(), seen)


def compile_cpp(src):
    """用 g++ -std=c++17 -O2 -Wall -Wextra -Werror 编译，返回可执行文件路径；没有 g++ 时跳过测试。内容没变时直接用缓存。"""
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    seen = {}
    _sources(src, seen)
    h = hashlib.sha256((_gxx_version() + " ".join(FLAGS)).encode())
    for p in sorted(seen):
        h.update(p.name.encode())
        h.update(seen[p])
    out = CACHE / h.hexdigest()[:24] / Path(src).stem
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    r = subprocess.run(["g++", *FLAGS, str(src), "-o", str(tmp)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    os.replace(tmp, out)                     # 原子地放进缓存，并行编译同一个文件也不会读到半个文件
    return out


def run(binary, stdin=""):
    return subprocess.run([str(binary)], input=stdin, capture_output=True, text=True, check=True).stdout
