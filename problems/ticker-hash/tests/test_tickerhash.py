import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import tickerhash as T  # noqa: E402


def test_roundtrip_and_order():
    ts = sorted(set(T.random_tickers(3000, 3) + ["BRK.B", "BF.A", "BF", "A", "ZZZZZZZZ", "X9"]))
    for s in ts:
        assert T.unpack8(T.pack8(s)) == s
        assert T.dec37(T.enc37(s)) == s
    assert all(T.pack8(a) < T.pack8(b) for a, b in zip(ts, ts[1:]))       # 整数顺序 = 字典序
    assert all(T.enc37(a) < T.enc37(b) for a, b in zip(ts, ts[1:]))
    assert T.enc37("9" * 12) < 2 ** 64 and T.dec37(T.enc37("ABCDEFGHIJ.Z")) == "ABCDEFGHIJ.Z"
    assert T.fnv1a64("a") == 0xAF63DC4C8601EC8C                            # FNV-1a 的标准测试值


def test_birthday_with_mixed_hash():
    keys = T.all_tickers(3)                                                # 18,278 个
    hs = [T.mix64(T.fnv1a64(k)) for k in keys]
    for bits in (16, 20):
        expect = len(keys) * (len(keys) - 1) / 2 / 2 ** bits
        got = T.collision_pairs(hs, bits)
        assert abs(got - expect) < 5 * expect ** 0.5                       # 泊松：标准差 ≈ √期望
    assert abs(T.p_collision(10 ** 6, 64) - 2.71e-8) < 1e-10


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "tickerhash.cpp"))
    ts = T.random_tickers(200, 5) + ["BRK.B", "BF.A"]
    out = cpprun.run(exe, "encode\n" + "\n".join(ts) + "\n").strip().split("\n")
    for s, line in zip(ts, out):
        name, p, e, f, ok = line.split()
        assert name == s and int(p, 16) == T.pack8(s) and int(e) == T.enc37(s) and int(f, 16) == T.fnv1a64(s) and ok == "1"
    keys = T.all_tickers(4)
    raw = [T.fnv1a64(k) for k in keys]
    mixed = [T.mix64(h) for h in raw]
    lines = cpprun.run(exe, "collide 24 28\n").strip().split("\n")
    for b, line in zip((24, 28), lines):
        parts = line.split()
        assert int(parts[3]) == T.collision_pairs(raw, b) and int(parts[5]) == T.collision_pairs(mixed, b)
    assert cpprun.run(exe, "bench 100000\n").split()[1] == "1"


def test_occ_roundtrip_and_order():
    codes = sorted(set(T.random_occ(3000, 1) + ["SPY   240621C00500000", "SPY   240621P00500000", "SPYG  240621C00500000"]))
    xs = [T.pack_occ(c) for c in codes]
    assert all(T.unpack_occ(x) == c for x, c in zip(xs, codes))
    assert all(a < b for a, b in zip(xs, xs[1:]))                          # 整数顺序 = 字符串顺序
    assert max(xs).bit_length() <= 76
