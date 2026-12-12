import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import worldcup as W  # noqa: E402
import dialogue as DL  # noqa: E402


def test_given_probabilities_match_hand():
    eq = (1 / 3, 1 / 3, 1 / 3)
    v, q = DL.values_probs([eq] * 4)
    v0 = W.values()
    assert all(abs(v[t] - v0[t]) < 1e-9 for t in W.TEAMS)
    v, q = DL.values_probs([(0.6, 0.25, 0.15), (0.5, 0.3, 0.2), eq, eq])
    assert abs(v["Mexico"] - 88.5) < 1e-9 and abs(v["South Korea"] - 65) < 1e-9
    assert abs(q["South Africa"] - 0.2 * 0.8875) < 1e-9 and abs(q["Czechia"] - 0.0225) < 1e-9
    assert abs(sum(v.values()) - (300 + 10 * (0.75 + 0.7 + 2 / 3 + 2 / 3))) < 1e-9


def test_old_rule_and_baskets():
    first, second = DL.group_a_old_rule()
    assert abs(sum(first.values()) - 1) < 1e-3 and abs(sum(second.values()) - 1) < 1e-3   # 净胜球截到 12
    assert second["South Korea"] < 2 / 3 and second["Czechia"] > 1 / 12
    q0 = {t: W.quote(round(2 * x) / 2) for t, x in W.values().items()}
    arb = DL.basket_arbitrage(q0, ["Mexico", "Canada"], 174, 175)
    assert arb["sum_ask"] == 166                                   # 开局时别人能买我们的成分、卖给对方组合，赚 8


def test_exam_script_runs():
    out = subprocess.run([sys.executable, "exam_dialogue.py"], cwd=HERE.parent / "code", capture_output=True, text=True, check=True).stdout
    assert out.strip()
