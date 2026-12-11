import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import summary as S  # noqa: E402


def test_every_r1_page_in_exactly_one_cluster():
    nums = sorted(n for n, *_ in S.r1_pages())
    clustered = sorted(n for v in S.CLUSTERS.values() for n in v)
    assert nums == clustered
    assert len(nums) == len(set(nums))


def test_concept_counts():
    C = S.concept_counts()
    d = {r[0]: r for r in C}
    assert d["R²"][1] >= 15 and d["标准误"][1] >= 15
    assert all(r[1] == len(r[3]) for r in C)
    names, M = S.concept_by_cluster(C, 5)
    assert len(names) == 5 and all(sum(row) == d[n][1] for n, row in zip(names, M))
