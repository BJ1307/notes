"""第 33 题：重构的面试程序逐阶段的表现；修好的 C++ 和 Python 对照；各种写法都给出合法且最少的分配。"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import machines as M  # noqa: E402
import stages as S  # noqa: E402

CODE = HERE.parent / "code"


def test_stage0_compile_error_is_missing_operator_less():
    r = S.build_and_run(S.stage_source(0))
    assert not r["compiled"]
    lines = S.first_compile_error(r["compile_errors"])
    assert any("no match for" in ln and "operator<" in ln for ln in lines)
    assert any("required from here" in ln for ln in lines)


def test_stage1_asan_overflow_on_else_line_not_if_line():
    src = S.stage_source(1)
    r = S.build_and_run(src)
    assert r["compiled"] and r["returncode"] != 0
    summary = "\n".join(S.asan_summary(r["stderr"]))
    assert "stack-buffer-overflow" in summary
    lines = src.splitlines()
    else_line = 1 + next(i for i, ln in enumerate(lines) if "machine = next_free_machine.machine;" in ln)
    if_line = 1 + next(i for i, ln in enumerate(lines) if "if (next_free_machine.next_free_time" in ln)
    assert f"stage.cpp:{else_line}" in summary and f"stage.cpp:{if_line}" not in summary


def test_use_after_erase_is_caught():
    r = S.build_and_run(S.apply(S.stage_source(3), [S.USE_AFTER_ERASE]))
    assert "heap-use-after-free" in "\n".join(S.asan_summary(r["stderr"]))


def test_stages_match_python_model_and_known_failures():
    fixed_cases = {"example": [(0, 0, 5), (1, 2, 5), (2, 5, 3)],
                   "equal_end": [(0, 0, 5), (1, 1, 4), (2, 5, 1), (3, 5, 1)],
                   "unsorted": [(0, 10, 1), (1, 0, 1)]}
    rng = random.Random(7)
    rand_cases = [[(i, rng.randrange(12), rng.randint(1, 5)) for i in range(rng.randint(3, 8))] for _ in range(3)]
    results = {}
    for k in range(2, 7):
        for name, tr in list(fixed_cases.items()) + [(f"r{i}", c) for i, c in enumerate(rand_cases)]:
            r = S.build_and_run(S.with_jobs(S.stage_source(k), tr), sanitize=False)
            got = S.parse_output(r["stdout"])
            assert got == M.reconstructed_model(M.jobs_from(tr), set(M.FIX_KEYS[:k])), (k, name)
            results[(k, name)] = got
    ex = M.jobs_from(fixed_cases["example"])
    assert results[(2, "example")][1] == 0 and results[(3, "example")][1] == 4
    assert results[(4, "example")] == ([(0, 0), (1, 1), (2, 0)], 2)
    # 朋友最后的状态（第 4 阶段）：同时结束的测试上，机器数打印错，而且用了 3 台
    pairs, tot = results[(4, "equal_end")]
    assert tot == 1 and len({m for _, m in pairs}) == 3
    assert results[(5, "equal_end")][1] == 2
    assert results[(5, "unsorted")][1] == 2 and results[(6, "unsorted")][1] == 1
    assert M.validate(ex, dict(results[(6, "example")][0]))


def test_fixed_cpp_demo_and_random_against_python():
    exe = cpprun.compile_cpp(CODE / "fixed.cpp")
    demo = cpprun.run(exe, "demo")
    assert demo.count("check=OK") == 9
    for seed in range(150):
        jobs = M.random_jobs(random.Random(seed).randint(0, 40), seed, horizon=30, max_dur=8)
        inp = "solve\n%d\n" % len(jobs) + "".join(f"{j.id} {j.start} {j.duration}\n" for j in jobs)
        out = list(map(int, cpprun.run(exe, inp).split()))
        machine_of, count = M.allocate_set_like(jobs)
        assert out[-1] == count == M.max_overlap(jobs)
        assert out[:-1] == [machine_of[j.id] for j in jobs]
        assert M.validate(jobs, machine_of)


def test_fixed_cpp_trace_matches_python_trace():
    exe = cpprun.compile_cpp(CODE / "fixed.cpp")
    jobs = M.random_jobs(12, 3, horizon=20, max_dur=6)
    inp = "trace\n%d\n" % len(jobs) + "".join(f"{j.id} {j.start} {j.duration}\n" for j in jobs)
    rows = cpprun.run(exe, inp).strip().splitlines()
    _, _, steps = M.allocate_set_like(jobs, trace=True)
    for row, (job, action, m, states) in zip(rows, steps):
        left, right = row.split("|")
        a = left.split()
        assert int(a[0]) == job.id and int(a[4]) == m and a[3] == {"新开": "new", "复用": "reuse"}[action]
        assert [tuple(map(int, x.split(":"))) for x in right.split()] == states


def closed_overlap(jobs):
    """端点严格（结束 == 开始也算冲突）时的最大重叠：开始事件排在结束事件前面。"""
    ev = sorted([(j.start, 0, 1) for j in jobs] + [(j.end, 1, -1) for j in jobs])
    cur = best = 0
    for _, _, d in ev:
        cur += d; best = max(best, cur)
    return best


def test_variants_all_valid_and_optimal():
    exe = cpprun.compile_cpp(CODE / "variants.cpp")
    assert "removed 2" in cpprun.run(exe, "erase_demo")
    for seed in range(120):
        jobs = M.random_jobs(random.Random(seed).randint(1, 30), seed, horizon=25, max_dur=6)
        inp = "all\n%d\n" % len(jobs) + "".join(f"{j.id} {j.start} {j.duration}\n" for j in jobs)
        for line in cpprun.run(exe, inp).strip().splitlines():
            name, cnt, *ms = line.split()
            cnt = int(cnt)
            if name == "strict_endpoint":
                assert cnt == closed_overlap(jobs)
                by = {}
                for j, m in zip(jobs, map(int, ms)):
                    by.setdefault(m, []).append((j.start, j.end))
                for iv in by.values():
                    iv.sort()
                    assert all(iv[k][1] < iv[k + 1][0] for k in range(len(iv) - 1))
                continue
            assert cnt == M.max_overlap(jobs), name
            if ms:
                assert M.validate(jobs, {j.id: int(m) for j, m in zip(jobs, ms)}), name
                assert len(set(ms)) == cnt, name


def test_python_heap_and_theorem_small_brute_force():
    for seed in range(300):
        jobs = M.random_jobs(random.Random(seed).randint(0, 7), seed, horizon=12, max_dur=5)
        machine_of, count = M.allocate_heap(jobs)
        assert M.validate(jobs, machine_of)
        assert count == M.max_overlap(jobs) == M.brute_force_min(jobs)


def test_exam_cpp_and_python_match():
    import machine_alloc_exam as E
    exe = cpprun.compile_cpp(CODE / "machine_alloc_exam.cpp")
    for seed in range(80):
        jobs = M.random_jobs(random.Random(seed).randint(1, 25), seed, horizon=20, max_dur=6)
        out = list(map(int, cpprun.run(exe, f"{len(jobs)}\n" + "".join(f"{j.start} {j.duration}\n" for j in jobs)).split()))
        assert out[-1] == M.max_overlap(jobs)
        assert M.validate(jobs, {j.id: m for j, m in zip(jobs, out[:-1])})
        py_machines, py_count = E.allocate([(j.start, j.duration) for j in jobs])
        assert py_count == out[-1]
        assert M.validate(jobs, {j.id: m for j, m in zip(jobs, py_machines)})


def test_lab_and_key_mutants():
    import mutants as X
    base = X.run_mutant(None, "plain")
    assert X.summarize(base) == "全部通过"
    tie = X.run_mutant("tie_missing", "plain")
    assert tie["lines"]["equal_free"] == "WRONG" and tie["lines"]["example"] == "ok"
    assert X.summarize(X.run_mutant("le_comparator", "plain")) == "全部通过"
    assert X.summarize(X.run_mutant("use_after_erase", "plain")) == "全部通过"
    assert "heap-use-after-free" in X.run_mutant("use_after_erase", "san")["error"]
    ewk = X.run_mutant("erase_wrong_key", "plain")["lines"]
    assert ewk["example"] == "ok" and ewk["back_to_back"] == "ok" and ewk["gap"] == "WRONG"
    sbe = X.run_mutant("sort_by_end", "plain")["lines"]
    assert all(v == "ok" for k, v in sbe.items() if k != "random") and not sbe["random"].startswith("0/")
    assert "signed integer overflow" in X.run_mutant("int_time", "san")["error"]


def test_comparator_trace_and_sort_by_end_counterexample():
    jobs = M.jobs_from([(0, 0, 5), (1, 1, 4), (2, 5, 1), (3, 5, 1)])
    rows = M.trace_with_comparator(jobs, "time")
    assert [r[4] for r in rows] == [True, False, True, False]
    assert [r[4] for r in M.trace_with_comparator(jobs, "time_id")] == [True] * 4
    js = M.jobs_from([(0, 3, 2), (1, 0, 3), (2, 2, 4), (3, 1, 1)])
    _, c_end = M.greedy_in_order(js, lambda j: (j.end, j.id))
    _, c_start = M.greedy_in_order(js, lambda j: (j.start, j.id))
    assert c_start == M.max_overlap(js) == 2 and c_end == 3
