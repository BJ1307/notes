"""第 31 题：任意到达顺序、重复下，消费者每一步都等于"收到的消息里 seq 最大的那条"；最终和生产者一致；
墓碑清理安全；朴素做法会出错；增量变体；C++ 与 Python 一致（含多线程）。"""
import random
import sys
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import kvstore as K  # noqa: E402


def expected_state(received):
    """定义："收到的这些消息"对应的状态 = 每个键取 seq 最大的那条消息。"""
    best = {}
    for m in received:
        if m.key not in best or m.seq > best[m.key].seq:
            best[m.key] = m
    return {k: m.value for k, m in best.items() if m.op == K.PUT}


def test_every_prefix_every_permutation_small():
    p = K.Producer()
    p.insert("A", 1); p.insert("B", 2); p.update("A", 3); p.delete("B"); p.insert("B", 5)
    for perm in permutations(p.log):
        c = K.Consumer()
        for i, m in enumerate(perm):
            c.on_message(m)
            assert c.snapshot() == expected_state(perm[: i + 1])
        assert c.snapshot() == p.state


def test_random_network_with_duplicates_and_gc():
    for seed in range(30):
        p = K.random_ops(400, 15, seed)
        arrivals = K.network(p.log, seed=seed, max_delay=50, p_dup=0.2)
        c = K.Consumer()
        for i, m in enumerate(arrivals):
            c.on_message(m)
            if i % 37 == 0:
                c.gc_tombstones()
            assert c.snapshot() == expected_state(arrivals[: i + 1])
        assert c.snapshot() == p.state and c.watermark == p.seq


def test_gc_then_late_duplicate_does_not_resurrect():
    p = K.Producer()
    a = p.insert("A", 1); d = p.delete("A")
    c = K.Consumer()
    c.on_message(a); c.on_message(d)
    assert c.gc_tombstones() == 1 and "A" not in c.entries
    c.on_message(a)                               # 很晚才到的重复 PUT
    assert c.get("A") is None


def test_naive_consumer_fails():
    p = K.Producer()
    a = p.insert("A", 1); d = p.delete("A")
    n = K.NaiveConsumer(); n.on_message(d); n.on_message(a)
    assert n.get("A") == 1 and p.state.get("A") is None       # 删除被"复活"


def test_ordered_consumer_for_increments():
    rng = random.Random(1)
    p = K.Producer()
    msgs = []
    for _ in range(300):
        k = f"k{rng.randrange(5)}"
        p.seq += 1
        m = K.Message(k, p.seq, K.ADD, rng.randrange(-5, 6)); msgs.append(m)
        p.state[k] = p.state.get(k, 0) + m.value
    c = K.OrderedConsumer()
    for m in K.network(msgs, seed=3, max_delay=30, p_dup=0.3):
        c.on_message(m)
    assert c.state == p.state and c.gap() == 0


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "kvstore.cpp")
    p = K.random_ops(300, 12, seed=7)
    arrivals = K.network(p.log, seed=7, max_delay=40, p_dup=0.2)
    lines = [f"put {m.key} {m.value}" if m.op == K.PUT else f"del {m.key}" for m in p.log]
    lines.append("deliver " + " ".join(str(m.seq) for m in arrivals))
    keys = sorted({m.key for m in p.log})
    lines += [f"get {k}" for k in keys] + ["dump", "gc", "threads 8 11"]
    out = cpprun.run(exe, "\n".join(lines) + "\n").splitlines()
    c = K.Consumer()
    flags = "".join("1" if c.on_message(m) else "0" for m in arrivals)
    assert out[0] == flags
    assert out[1:1 + len(keys)] == [str(c.get(k)) if c.get(k) is not None else "(none)" for k in keys]
    assert out[1 + len(keys)].split() == [f"{k}={v}" for k, v in sorted(c.snapshot().items())]
    assert int(out[2 + len(keys)]) == c.gc_tombstones()
    assert out[3 + len(keys)] == "same"


def test_exam_python_and_cpp():
    import kvstore_exam as X
    p = K.random_ops(300, 12, seed=3)
    arrivals = K.network(p.log, seed=3, max_delay=40, p_dup=0.2)
    keys = sorted({m.key for m in p.log})
    ref, ex = K.Consumer(), X.Consumer()
    flags = []
    for m in arrivals:
        a = ref.on_message(m)
        b = ex.on_message(X.Msg(m.key, m.seq, m.op == K.DEL, m.value))
        assert a == b
        flags.append(a)
    assert all(ref.get(k) == ex.get(k) for k in keys)
    exe = cpprun.compile_cpp(HERE.parent / "code" / "kvstore_exam.cpp")
    lines = [f"put {m.key} {m.value}" if m.op == K.PUT else f"del {m.key}" for m in p.log]
    lines += [f"deliver {m.seq}" for m in arrivals] + [f"get {k}" for k in keys]
    out = cpprun.run(exe, "\n".join(lines) + "\n").splitlines()
    assert [l.endswith("applied") for l in out[:len(arrivals)]] == flags
    assert out[len(arrivals):] == [f"{k} = " + (str(ref.get(k)) if ref.get(k) is not None else "(none)") for k in keys]
