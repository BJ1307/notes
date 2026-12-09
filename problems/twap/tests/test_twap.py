"""讲义里每个关键结论对应一个测试。运行：pytest problems/twap/tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import twap as tw  # noqa: E402


def test_interviewer_example_recovered_exactly():
    rng = np.random.default_rng(0)
    tape = tw.make_tape(3600, 0.3, [dict(t0=600, dt=6.5, q=20, m=30, side=1)], rng)
    det = tw.detect(tape, tol=0.05, m_min=6)
    hit = det[(det.side == 1) & (det.qty == 20)]
    assert len(hit) == 1
    r = hit.iloc[0]
    assert r["m"] == 30 and abs(r["dt"] - 6.5) < 1e-9 and abs(r["start"] - 600) < 1e-9   # 每笔手数、间隔、笔数、起点都对


def test_fixed_dt_dp_matches_bruteforce():
    rng = np.random.default_rng(1)
    for _ in range(200):
        t = np.sort(rng.uniform(0, 30, rng.integers(2, 12)))
        dt, tol = 3.0, 0.4
        L, prev = tw.longest_chain_fixed_dt(t, dt, tol)
        best = 1                                                     # 穷举所有子序列，找满足相邻间隔条件的最长的
        n = len(t)
        for mask in range(1, 1 << n):
            idx = [i for i in range(n) if mask >> i & 1]
            if all(abs(t[b] - t[a] - dt) <= tol for a, b in zip(idx, idx[1:])):
                best = max(best, len(idx))
        assert L.max() == best
        chain = tw.backtrack(prev, int(L.argmax()))
        assert all(abs(t[b] - t[a] - dt) <= tol for a, b in zip(chain, chain[1:]))


def test_two_interleaved_parents_same_size_are_separated():
    rng = np.random.default_rng(2)
    parents = [dict(t0=100, dt=6.5, q=20, m=25, side=1), dict(t0=103.0, dt=6.5, q=20, m=25, side=1)]
    tape = tw.make_tape(1200, 0.3, parents, rng)
    det = tw.detect(tape, tol=0.05, m_min=6)
    _, _, per = tw.score(det, tape)
    assert per[0] == 1.0 and per[1] == 1.0
    assert len(det[(det.qty == 20) & (det.side == 1)]) == 2


def test_false_chain_formula_matches_simulation():
    rng = np.random.default_rng(3)
    dur, rate, tol = 7200, 0.3, 0.05
    lam = rate * 0.5 * tw.SIZE_PMF.set_index("qty").p[1]
    counts = []
    for _ in range(15):
        bg = tw.background(dur, rate, rng)
        t = np.sort(bg[(bg.side == 1) & (bg.qty == 1)].t.to_numpy())
        counts.append(sum(len(c) >= 4 for c, _ in tw.find_chains(t, tol, 3, refit=False)))
    theory = tw.expected_false_chains(lam * dur, lam, tol, 4, (120 - 0.5) / (2 * tol))
    assert 0.3 * theory < np.mean(counts) + 0.05 < 3 * theory + 0.2


def test_m_min_grows_with_rate_and_tolerance():
    a = tw.m_min_for(500, 0.07, 0.05, 1200)
    b = tw.m_min_for(500, 0.07, 0.5, 1200)
    c = tw.m_min_for(20, 0.002, 0.05, 1200)
    assert b > a > c


def test_refit_helps_with_jitter():
    rng = np.random.default_rng(4)
    rec = {True: [], False: []}
    for _ in range(15):
        tape = tw.make_tape(1800, 0.3, [dict(t0=200, dt=6.5, q=1, m=30, side=1, jitter=0.3)], rng)
        for refit in (True, False):
            det = tw.detect(tape, tol=0.6, m_min=6, refit=refit)
            rec[refit].append(tw.score(det, tape)[0])
    assert np.mean(rec[True]) >= np.mean(rec[False])
    assert np.mean(rec[True]) > 0.8


def test_end_posterior():
    assert tw.alive_posterior(1, 0.95, 0.0) == 0.0                   # 不会漏单：一个空时刻就能断定结束
    assert tw.slots_to_declare(0.95, 0.0) == 1
    p = [tw.alive_posterior(j, 0.95, 0.3) for j in range(1, 6)]
    assert all(a > b for a, b in zip(p, p[1:]))                      # 空的时刻越多，越可能已经结束
    assert tw.slots_to_declare(0.95, 0.3) > tw.slots_to_declare(0.95, 0.1) > 1


def test_end_posterior_matches_simulation():
    rng = np.random.default_rng(5)
    rho, miss, j = 0.9, 0.3, 2
    alive_cnt = total = 0
    for _ in range(200_000):                                         # 从"刚看到一笔"开始模拟接下来 j 个时刻
        alive, seen = True, False
        for _ in range(j):
            if alive and rng.random() < rho:
                if rng.random() >= miss:
                    seen = True
            else:
                alive = False
        if not seen:
            total += 1
            alive_cnt += alive
    assert abs(alive_cnt / total - tw.alive_posterior(j, rho, miss)) < 0.01


def test_exam_version_matches_library():
    rng = np.random.default_rng(6)
    tape = tw.make_tape(3600, 0.3, [dict(t0=300, dt=6.5, q=20, m=30, side=1), dict(t0=1500, dt=10.0, q=5, m=40, side=-1)], rng)
    exam = tw.find_twaps(list(zip(tape.t, tape.side, tape.qty)), tol=0.05, m_min=6)
    lib = tw.detect(tape, tol=0.05, m_min=6, refit=False)
    assert sorted((s, q, len(ts)) for s, q, _, ts in exam) == sorted(zip(lib.side, lib.qty, lib["m"]))


def test_end_detection_tradeoff():
    rng = np.random.default_rng(9)
    early1, delay1 = tw.simulate_end_detection(0.95, 0.3, 1, 20_000, rng)
    early5, delay5 = tw.simulate_end_detection(0.95, 0.3, 5, 20_000, rng)
    assert early1 > early5                                           # 等得越久，越少误判
    assert delay5 > delay1                                           # 但发现得越晚
    e0, d0 = tw.simulate_end_detection(0.95, 0.0, 1, 5_000, rng)
    assert e0 == 0 and abs(d0 - 1) < 1e-9                            # 不漏单：一个空时刻就宣布，从不误判


def test_live_tracker_declares_end_right_after_missing_slot():
    rng = np.random.default_rng(10)
    tape = tw.make_tape(1200, 0.3, [dict(t0=100, dt=6.5, q=20, m=12, side=1)], rng)
    rows = tape.index[tape.parent == 0][:6]                          # 用前 6 笔初始化
    times, ended = tw.run_live(tape, rows, tol=0.05, rho=0.95, miss=0.0, clock_step=0.01)
    assert len(times) == 12                                          # 后面 6 笔都实时接上了
    last = 100 + 6.5 * 11
    assert abs(ended - (last + 6.5 + 0.05)) < 0.02                   # 下一笔该来却没来的那一刻宣布结束
