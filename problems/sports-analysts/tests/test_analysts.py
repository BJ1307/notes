import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import analysts as S  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("exam_sports_analysts", str(HERE.parent / "code" / "analysts_exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 按路径加载，避免和其他题的 exam.py 同名
warnings.filterwarnings("ignore")
TRAIN, TEST, TRUTH = S.simulate(0)


def test_data_and_features():
    assert (TRAIN.sport == "basketball").sum() == 3 and (TEST.sport == "basketball").sum() == 1
    assert TRUTH["train"].year.is_monotonic_increasing and "year" not in TRAIN.columns
    city = S.home_cities(TRAIN)
    right = sum(city[t] == TRUTH["city"][t] for t in city.index)
    assert right >= len(city) - 2                                   # 只有比赛极少的队可能猜错
    d = S.add_at_home(TRAIN, city)
    rate = d.groupby("at_home").home_win.mean()
    assert rate[1] > rate[0] > rate[-1]                             # 主场优势只在主队城市


def test_method_ranking():
    city = S.home_cities(TRAIN)
    tr, te = S.add_at_home(TRAIN, city), S.add_at_home(TEST, city)
    h, scores = S.choose_half_life(tr)
    acc = {k: (v == te.home_win.to_numpy()).mean() for k, v in S.predict_all(tr, te, h).items()}
    oracle = ((TRUTH["test"].gap > 0).to_numpy() == te.home_win.to_numpy()).mean()
    naive = max(acc["多数票（10 人里 ≥ 5 人看好主队）"], acc["只信 60 年总命中率最高的人"])
    timed = acc[f"逻辑回归，半衰期 {h:g} 年加权"]
    assert naive < 0.60 < acc["逻辑回归，60 年同等权重"] < timed < oracle and timed > 0.66
    assert scores[None] < scores[h]                                 # 验证集上也是加权更好


def test_exam_and_cpp(tmp_path):
    pred, best, _ = exam.solve(TRAIN, TEST)
    assert (pred == TEST.home_win.to_numpy()).mean() > 0.66 and best < 100
    import cpprun
    exe = cpprun.compile_cpp(HERE.parent / "code" / "analysts_exam.cpp")
    TRAIN.to_csv(tmp_path / "train.csv", index=False); TEST.to_csv(tmp_path / "test.csv", index=False)
    out = subprocess.run([str(exe), str(tmp_path / "train.csv"), str(tmp_path / "test.csv"), str(best)],
                         capture_output=True, text=True, check=True).stdout
    flat, decay = [float(x) for x in re.findall(r"测试命中率 ([\d.]+)", out)]
    city = S.home_cities(TRAIN)
    tr, te = S.add_at_home(TRAIN, city), S.add_at_home(TEST, city)
    py = (S.fit_logit(tr, best).predict(S.features(te)) == te.home_win.to_numpy()).mean()
    assert abs(decay - py) < 0.003 and flat < decay


def test_logistic_regression_is_the_right_choice():
    city = S.home_cities(TRAIN)
    tr, te = S.add_at_home(TRAIN, city), S.add_at_home(TEST, city)
    g, b0, b1 = S.rating_logodds(tr, "a8")
    resid = g["logit"].to_numpy()[1:-1] - (b0 + b1 * (g.index.to_numpy()[1:-1] - 4.5))
    assert np.abs(resid).max() < 0.25                               # 中间各档基本在直线上
    cmp = S.compare_models(tr, te, 2)
    lr = cmp["逻辑回归（打分当数字，12 个参数）"]
    assert all(lr[0] >= v[0] and lr[1] <= v[1] for v in cmp.values())   # 命中率最高、对数损失最低
    assert cmp["朴素贝叶斯（假设分析师互相独立）"][1] > lr[1] + 0.05     # 朴素贝叶斯过度自信
    assert all(v[0] > v[2] for v in cmp.values())                    # 时间加权对每个模型都有用


def test_extensions():
    city = S.home_cities(TRAIN)
    tr, te = S.add_at_home(TRAIN, city), S.add_at_home(TEST, city)
    y = te.home_win.to_numpy()
    base = (S.fit_logit(tr, 2).predict(S.features(te)) == y).mean()
    trend = (S.predict_trend(S.fit_trend(tr, 2), te) == y).mean()
    online = (S.online_predict(tr, te, 2) == y).mean()
    assert trend < base                       # 外推趋势反而更差
    assert abs(online - base) < 0.01          # 在线更新几乎不变
    for yr, want in ((60, 0.48), (65, 0.456)):  # 拓展 1 的手算
        k, v = -0.8 + 2.6 * yr / 70, 1.0713
        assert abs(k * v / (k * k * v + 1) - want) < 0.005
