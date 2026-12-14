"""第 62 题：一个能跑的、事件驱动的自动交易系统骨架。

模块（和页面里的架构图一一对应）：
  FeedHandler   收行情消息，检查序号；发现缺口就把盘口标记为"不可信"，请求快照，等快照到了再恢复
  Book          最新的买一、卖一（价格都用整数个最小价位，避免浮点误差）
  Strategy      均值回归：目标仓位 = −clip(round(2·(mid − EMA)), ±5)；故意在三个时刻犯错，用来演示风控
  RiskManager   下单前检查：单笔数量、最坏情况仓位、价格偏离、下单频率、盘口是否可信、是否已熔断
  OMS           订单状态机 NEW → ACKED → FILLED / CANCELED，或者 REJECTED；跟踪在途订单
  Exchange      模拟交易所：订单晚 1 个时间步到达，按那时的盘口撮合 IOC 限价单
  Position/PnL  按成交更新仓位和现金，按中间价算盯市盈亏；亏损超过上限就熔断（kill switch）：撤单、平仓、停止交易
随机数用 splitmix64，所有价格是整数，结果可复现。
"""
from dataclasses import dataclass, field

MASK = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


def splitmix64(seed, n):
    """第 i 个随机数 = 搅拌(seed + i·GOLDEN)，纯 Python 整数实现（和 numpy 版相同）。"""
    out = []
    for i in range(1, n + 1):
        z = (seed + i * GOLDEN) & MASK
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        out.append(z ^ (z >> 31))
    return out


def make_feed(n, seed, trend=False, gap=(400, 403)):
    """生成 n 条行情消息 (序号, 中间价)，价格是整数个最小价位，每步 −1/0/+1。
    正常的一天：价格围绕 10000 来回波动（偏离越多，往回走的概率越大），均值回归策略有优势；
    单边的一天：每步涨的概率 1/2、跌的概率 1/4，一路上涨，均值回归策略会一直逆势加仓。
    序号落在 [gap[0], gap[1]) 的消息"在网络上丢了"，不会送到我们这里。"""
    u = splitmix64(seed, n)
    mid, msgs = 10_000, []
    for t in range(n):
        x = (u[t] >> 11) * 2.0 ** -53                          # [0, 1) 上的均匀数
        if trend:
            p_down, p_up = 0.25, 0.5
        else:
            dev = mid - 10_000
            p_down = min(0.62, max(0.05, 1 / 3 + 0.04 * dev))  # 价格偏高时更可能下跌
            p_up = min(0.62, max(0.05, 1 / 3 - 0.04 * dev))
        mid += -1 if x < p_down else (1 if x >= 1 - p_up else 0)
        if not (gap[0] <= t + 1 < gap[1]):
            msgs.append((t + 1, mid))
    return msgs


@dataclass
class Order:
    oid: int
    side: int          # +1 买，−1 卖
    qty: int
    price: int         # 限价（整数价位）
    sent: int          # 发出的时间步
    state: str = "NEW"


@dataclass
class Limits:
    max_qty: int = 10          # 单笔最大数量（防"胖手指"）
    max_pos: int = 8           # 最坏情况下的最大持仓（已有仓位 + 在途订单）
    band: int = 5              # 限价偏离参考价不能超过 5 个价位
    max_orders: int = 3        # 每 10 个时间步最多 3 笔订单
    window: int = 10
    max_loss: int = -150       # 盯市亏损到这个数就熔断


@dataclass
class System:
    limits: Limits = field(default_factory=Limits)
    expected_seq: int = 1
    stale: bool = False
    recover_at: int = -1
    bid: int = 0
    ask: int = 0
    mid: int = 0
    ema: float = 0.0
    pos: int = 0
    cash: int = 0
    killed_at: int = -1
    gap_seq: int = -1
    recovered_at: int = -1
    next_oid: int = 1
    open_orders: list = field(default_factory=list)
    sent_times: list = field(default_factory=list)
    counts: dict = field(default_factory=lambda: {"sent": 0, "filled": 0, "canceled": 0})
    rejects: dict = field(default_factory=lambda: {k: 0 for k in ("qty", "position", "band", "rate", "stale", "killed")})
    history: list = field(default_factory=list)

    # ---------- 行情 ----------
    def on_market_data(self, t, seq, mid):
        if seq != self.expected_seq and not self.stale:      # 序号跳了：中间丢了消息
            self.stale = True
            self.gap_seq = self.expected_seq
            self.recover_at = t + 5                           # 请求快照，5 个时间步后到
        self.expected_seq = seq + 1
        if self.stale and t >= self.recover_at:               # 快照到了：用快照重建盘口
            self.stale = False
            self.recovered_at = t
        self.mid, self.bid, self.ask = mid, mid - 1, mid + 1
        self.ema = float(mid) if self.ema == 0.0 else self.ema + 0.01 * (mid - self.ema)

    # ---------- 风控 ----------
    def risk_check(self, t, side, qty, price):
        L = self.limits
        if self.killed_at >= 0:
            return "killed"
        if self.stale:
            return "stale"
        if qty <= 0 or qty > L.max_qty:
            return "qty"
        pend_buy = sum(o.qty for o in self.open_orders if o.side > 0)     # 在途的买单可能全部成交
        pend_sell = sum(o.qty for o in self.open_orders if o.side < 0)    # 在途的卖单也可能全部成交
        if side > 0 and self.pos + pend_buy + qty > L.max_pos:           # 最坏的多头：已有 + 在途买单 + 这一笔
            return "position"
        if side < 0 and self.pos - pend_sell - qty < -L.max_pos:          # 最坏的空头：已有 − 在途卖单 − 这一笔
            return "position"
        if abs(price - self.mid) > L.band:
            return "band"
        recent = [s for s in self.sent_times if s > t - L.window]
        if len(recent) >= L.max_orders:
            return "rate"
        return None

    def send(self, t, side, qty, price):
        reason = self.risk_check(t, side, qty, price)
        if reason:
            self.rejects[reason] += 1
            return None
        o = Order(self.next_oid, side, qty, price, t)
        self.next_oid += 1
        self.open_orders.append(o)
        self.sent_times.append(t)
        self.counts["sent"] += 1
        return o

    # ---------- 策略 ----------
    def strategy(self, t):
        """均值回归：目标仓位 = −clip(round(2·(mid − EMA)), ±5)，和目标差 3 手以上才调仓。
        这里故意不检查盘口是否可信：演示风控作为最后一道防线把它拦住。"""
        if self.killed_at >= 0:
            return
        pending = sum(o.side * o.qty for o in self.open_orders)
        if t == 1000:                                          # 故意的 bug 1：数量多写了两个 0
            self.send(t, 1, 500, self.ask)
            return
        if t == 1200:                                          # 故意的 bug 2：重试时没看在途订单，往同方向再下 9 手
            side = 1 if self.pos + pending >= 0 else -1
            self.send(t, side, 9, self.ask if side > 0 else self.bid)
            return
        if t == 1500:                                          # 故意的 bug 3：价格单位弄错，偏离 100 个价位
            self.send(t, 1, 1, self.ask + 100)
            return
        target = -max(-5, min(5, round(2.0 * (self.mid - self.ema))))
        diff = target - (self.pos + pending)
        if abs(diff) >= 3:
            side = 1 if diff > 0 else -1
            self.send(t, side, abs(diff), self.ask if side > 0 else self.bid)

    # ---------- 交易所（订单晚 1 步到达）----------
    def exchange(self, t):
        still = []
        for o in self.open_orders:
            if o.sent >= t:                                    # 这一步才发出的，下一步才到交易所
                still.append(o)
                continue
            marketable = o.price >= self.ask if o.side > 0 else o.price <= self.bid
            if marketable and not self.stale:
                fill_px = self.ask if o.side > 0 else self.bid
                self.pos += o.side * o.qty
                self.cash -= o.side * o.qty * fill_px
                o.state = "FILLED"
                self.counts["filled"] += 1
            else:                                              # IOC：不能马上成交就撤
                o.state = "CANCELED"
                self.counts["canceled"] += 1
        self.open_orders = still

    def pnl(self):
        return self.cash + self.pos * self.mid

    def kill_switch(self, t):
        if self.killed_at < 0 and self.pnl() <= self.limits.max_loss:
            self.killed_at = t
            for o in self.open_orders:                         # 熔断第一步：撤掉所有在途订单
                o.state = "CANCELED"
                self.counts["canceled"] += 1
            self.open_orders = []
            if self.pos != 0:                                  # 第二步：发一笔只减仓的平仓单（不走策略、价格放宽到风控上限）
                side = -1 if self.pos > 0 else 1
                px = self.ask + self.limits.band if side > 0 else self.bid - self.limits.band
                self.open_orders.append(Order(self.next_oid, side, abs(self.pos), px, t))
                self.next_oid += 1
                self.counts["sent"] += 1


def run(n=2000, seed=1, trend=False, limits=None):
    """主循环：每个时间步依次处理 行情 → 交易所撮合 → 盈亏和熔断 → 策略下单。limits 不给就用默认的风控参数。"""
    sys_ = System(limits=limits or Limits())
    msgs = dict(make_feed(n, seed, trend))
    for t in range(1, n + 1):
        if t in msgs:                                           # 丢了的消息这一步什么也收不到
            sys_.on_market_data(t, t, msgs[t])
        sys_.exchange(t)
        sys_.kill_switch(t)
        sys_.strategy(t)
        sys_.history.append((t, sys_.mid, sys_.pos, sys_.pnl(), sys_.stale, sys_.killed_at >= 0))
    return sys_


def summary(s):
    r = s.rejects
    return (f"sent {s.counts['sent']} filled {s.counts['filled']} canceled {s.counts['canceled']} "
            f"rej_qty {r['qty']} rej_pos {r['position']} rej_band {r['band']} rej_rate {r['rate']} "
            f"rej_stale {r['stale']} rej_killed {r['killed']} gap_seq {s.gap_seq} recovered {s.recovered_at} "
            f"killed {s.killed_at} pos {s.pos} pnl {s.pnl()}")


if __name__ == "__main__":
    print("正常的一天:", summary(run(2000, 1, False)))
    print("单边上涨的一天:", summary(run(2000, 1, True)))
