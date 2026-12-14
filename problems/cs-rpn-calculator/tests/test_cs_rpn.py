import random
import sys
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import cs_rpn as R
import rpn_exam as E


def test_basic_and_order():
    assert R.evaluate("1 2 3 * +".split()) == 7
    assert R.evaluate("1 2 + 3 *".split()) == 9
    assert R.evaluate("1 2 - 3 *".split()) == -3
    assert R.evaluate("8 2 /".split()) == 4
    assert abs(R.evaluate("1 2 pi * +".split()) - 7.2831852) < 1e-12
    assert R.evaluate("1 2 3 4 sum".split()) == 10 and R.OPS["max3"].arity == 3 and R.OPS["sum"].arity == -1


@pytest.mark.parametrize("bad", [["1", "+"], ["1", "2"], ["1", "x", "+"], ["nan"], ["1_000"], []])
def test_errors(bad):
    with pytest.raises(R.RPNError):
        R.evaluate(bad)


def test_against_python_eval():
    rng = random.Random(0)
    for _ in range(300):
        toks = [str(rng.randint(1, 9))]
        for _ in range(rng.randint(1, 6)):
            toks += [rng.choice("+-*/"), "(" , str(rng.randint(1, 9)), rng.choice("+-*"), str(rng.randint(1, 9)), ")"]
        try:
            want = eval(" ".join(toks))
        except ZeroDivisionError:
            with pytest.raises(ZeroDivisionError):
                R.evaluate(R.to_rpn(toks))
            continue
        assert abs(R.evaluate(R.to_rpn(toks)) - want) < 1e-9


def test_interviewee_quirks():
    assert R.interviewee_solution(["1", "2"]) == 2.0                 # 多余的数被悄悄忽略
    with pytest.raises(IndexError):
        R.interviewee_solution(["1", "+"])


def test_exam_matches_and_constants():
    assert R.random_check(E.rpn, trials=500) == R.random_check(R.evaluate, trials=500)
    assert R.random_check(E.rpn, trials=500)[1] == 0.0
    assert E.rpn(["1", "2", "pi", "*", "+"]) == 1 + 2 * 3.1415926 and E.rpn(["pi", "neg"]) == -3.1415926
    for bad in (["1", "+"], ["1", "2"], ["x"]):
        with pytest.raises(ValueError):
            E.rpn(bad)
    assert R.heights("1 2 3 * +".split()) == [1, 2, 3, 2, 1]
