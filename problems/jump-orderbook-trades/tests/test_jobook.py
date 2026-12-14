import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(HERE))
import jobook as J  # noqa: E402
from jobook_exam import OrderBook  # noqa: E402


def test_hand_example():
    ob = J.demo_book()
    assert ob.trade("buy", 102, 6) == 0
    assert ob.depth("sell", 5) == [(102, 2), (103, 4)]
    assert ob.depth("buy", 5) == [(99, 2), (98, 6), (97, 4)]


def test_incremental_steps_script():
    out = subprocess.run([sys.executable, str(HERE / "jobook_steps.py")], capture_output=True, text=True, check=True).stdout
    assert out.count("通过") == 3


def test_three_implementations_agree_on_random_streams():
    for seed in range(4):
        assert J.compare_on_stream(n=1500, seed=seed) == 0


def test_edge_cases():
    ob = OrderBook()
    assert ob.best("buy") is None and ob.depth("sell", 3) == [] and ob.trade("buy", 100, 5) == 5
    ob.update("sell", 100, 0)
    assert ob.best("sell") is None
    ob.update("sell", 100, 3); ob.update("sell", 100, 7)
    assert ob.best("sell") == (100, 7)
