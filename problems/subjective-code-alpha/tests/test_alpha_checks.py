import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import alpha_checks as A  # noqa: E402


def test_numbers():
    assert abs(A.expected_max_sim(2) - 1 / 3.141592653589793 ** 0.5) < 0.01
    for M in (5, 20, 100):
        assert abs(A.expected_max_sim(M) - A.blom(M)) < 0.03
    assert abs(A.bonferroni_t(20) - 2.807) < 1e-3
    assert abs(A.combined_sharpe(1, 0.5, 0.5) - 1) < 1e-12
    assert abs(A.combined_sharpe(1, 0.5, 0) - 1.25 ** 0.5) < 1e-12
    sim, theory = A.overlap_false_positive(5, 500, 20_000)
    assert abs(sim - theory) < 0.02
