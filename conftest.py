"""全站测试的公共设置：给少数慢测试打上 slow 标记，默认跳过。"""
import pytest

# 每个都要好几秒（大规模模拟、真实行情回放、编译很多变体）；改到这些题时 tools/test_changed.py 会自动带上 --all
SLOW = (
    "problems/sandwich-split/tests/test_sandwich.py::test_milp_small",
    "problems/machine-allocation-debug/tests/test_machine_alloc.py::test_stages_match_python_model_and_known_failures",
    "problems/machine-allocation-debug/tests/test_machine_alloc.py::test_lab_and_key_mutants",
    "problems/lob-code-test/tests/test_book.py::test_real_days",
    "problems/lob-code-test/tests/test_book.py::test_random_streams_against_brute_force",
    "problems/ridge-penalty-constraint/tests/test_duality.py::test_penalized_equals_constrained_and_kkt",
    "problems/variable-screening/tests/test_screen.py::test_pca_issues_and_hft",
    "problems/convince-improvement/tests/test_improve.py::test_selection_bias_and_holdout",
    "problems/feature-inclusion-test/tests/test_featuretest.py::test_calibration_and_hac",
    "problems/five-person-app/tests/test_fiveapp.py::test_lower_bound",
)


def pytest_addoption(parser):
    parser.addoption("--all", action="store_true", help="连 slow 测试一起跑")


def pytest_collection_modifyitems(config, items):
    run_all = config.getoption("--all") or "slow" in (config.getoption("-m") or "")
    skip = pytest.mark.skip(reason="慢测试，默认跳过；加 --all 运行")
    for item in items:
        if item.nodeid.startswith(SLOW):
            item.add_marker(pytest.mark.slow)
            if not run_all:
                item.add_marker(skip)
