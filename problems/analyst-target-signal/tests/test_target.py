import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import target_exam as E  # noqa: E402


def toy():
    est = pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-02", "2024-01-10", "2024-02-15", "2023-01-05", "2024-02-20"]),
        "stock": ["X", "X", "X", "X", "Y"],
        "analyst": ["a", "b", "a", "c", "a"],
        "target": [110.0, 120.0, 130.0, 500.0, 50.0]})
    days = pd.bdate_range("2024-01-01", "2024-03-29")
    px = pd.DataFrame({"X": 100.0, "Y": 40.0}, index=days)
    return est, px


def test_snapshot_keeps_latest_and_drops_stale():
    est, px = toy()
    s = E.snapshot(est, pd.Timestamp("2024-03-01"))
    assert s.loc[("X", "a")] == 130.0 and s.loc[("X", "b")] == 120.0
    assert ("X", "c") not in s.index                       # 一年以前的目标价已经过期
    s0 = E.snapshot(est, pd.Timestamp("2024-02-14"))
    assert s0.loc[("X", "a")] == 110.0                     # 还看不到 2 月 15 日的修正


def test_features_values():
    est, px = toy()
    f = E.features(est, px, [pd.Timestamp("2024-03-01")]).set_index("stock")
    assert f.loc["X", "n"] == 2
    assert np.isclose(f.loc["X", "ir_med"], np.median(np.log([1.3, 1.2])))
    assert np.isclose(f.loc["X", "rev"], np.log(130 / 110) / 2 + 0.0 / 2)   # a 上调、b 不变
    assert np.isclose(f.loc["X", "breadth"], 0.5)
    assert np.isnan(f.loc["Y", "rev"]) and f.loc["Y", "n"] == 1
