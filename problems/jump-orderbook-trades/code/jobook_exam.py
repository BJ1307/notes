import bisect


class BookSide:
    def __init__(self, is_bid):
        self.sign = 1 if is_bid else -1
        self.keys = []
        self.qty = {}

    def set(self, price, qty):
        k = self.sign * price
        if qty > 0:
            if k not in self.qty:
                bisect.insort(self.keys, k)
            self.qty[k] = qty
        elif k in self.qty:
            del self.qty[k]
            self.keys.pop(bisect.bisect_left(self.keys, k))

    def best(self):
        if not self.keys:
            return None
        k = self.keys[-1]
        return self.sign * k, self.qty[k]

    def top(self, n):
        return [(self.sign * k, self.qty[k]) for k in reversed(self.keys[max(len(self.keys) - n, 0):])]


class OrderBook:
    def __init__(self):
        self.bids, self.asks = BookSide(True), BookSide(False)

    def update(self, side, price, qty):
        (self.bids if side == "buy" else self.asks).set(price, qty)

    def trade(self, side, price, qty):
        book = self.asks if side == "buy" else self.bids
        while qty > 0 and book.keys:
            p, q = book.best()
            if (p > price) if side == "buy" else (p < price):
                break
            take = min(qty, q)
            book.set(p, q - take)
            qty -= take
        return qty

    def best(self, side):
        return (self.bids if side == "buy" else self.asks).best()

    def depth(self, side, n):
        return (self.bids if side == "buy" else self.asks).top(n)
