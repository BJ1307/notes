import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from jobook_exam import OrderBook  # noqa: E402

ob = OrderBook()
ob.update("buy", 99, 2); ob.update("buy", 98, 6); ob.update("sell", 101, 5)
assert ob.best("buy") == (99, 2) and ob.best("sell") == (101, 5)
ob.update("buy", 99, 0)
assert ob.best("buy") == (98, 6)
print("第 1 步 update + best：通过")

ob.update("sell", 103, 4); ob.update("sell", 102, 3)
assert ob.depth("sell", 2) == [(101, 5), (102, 3)]
assert ob.depth("buy", 5) == [(98, 6)] and ob.depth("buy", 0) == []
print("第 2 步 depth：通过")

assert ob.trade("buy", 102, 6) == 0
assert ob.depth("sell", 3) == [(102, 2), (103, 4)]
assert ob.trade("buy", 100, 3) == 3
assert ob.trade("sell", 97, 10) == 4
assert ob.best("buy") is None
print("第 3 步 trade：通过")
