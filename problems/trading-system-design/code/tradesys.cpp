// 第 62 题：事件驱动的自动交易系统骨架（C++17，只用标准库），和 Python 版逐项相同。
// 模块：行情处理（序号缺口 → 盘口不可信 → 快照恢复）、策略、下单前风控、订单管理（状态机）、
//       模拟交易所（订单晚 1 步到达，撮合 IOC 限价单）、仓位与盈亏、熔断（撤单 + 平仓 + 停止）。
// 用法（stdin）：N SEED TREND（TREND = 0 正常的一天，1 单边上涨的一天）
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

// ---------- 随机数：splitmix64，和 Python 版相同 ----------
std::vector<uint64_t> splitmix64(uint64_t seed, size_t n) {
    std::vector<uint64_t> out(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        out[i] = z ^ (z >> 31);
    }
    return out;
}

// ---------- 行情：价格是整数个最小价位，序号在 [gap_lo, gap_hi) 的消息丢失 ----------
std::map<int, long> make_feed(int n, uint64_t seed, bool trend, int gap_lo = 400, int gap_hi = 403) {
    const auto u = splitmix64(seed, static_cast<size_t>(n));
    const double two53 = std::ldexp(1.0, -53);
    long mid = 10000;
    std::map<int, long> msgs;                                   // 序号 → 中间价
    for (int t = 0; t < n; ++t) {
        const double x = static_cast<double>(u[static_cast<size_t>(t)] >> 11) * two53;   // [0, 1)
        double p_down, p_up;
        if (trend) {
            p_down = 0.25; p_up = 0.5;                          // 单边上涨
        } else {
            const double dev = static_cast<double>(mid - 10000);
            p_down = std::min(0.62, std::max(0.05, 1.0 / 3 + 0.04 * dev));   // 偏高时更可能下跌
            p_up = std::min(0.62, std::max(0.05, 1.0 / 3 - 0.04 * dev));
        }
        mid += x < p_down ? -1 : (x >= 1 - p_up ? 1 : 0);
        if (!(gap_lo <= t + 1 && t + 1 < gap_hi)) msgs[t + 1] = mid;
    }
    return msgs;
}

enum class State { NEW, FILLED, CANCELED };

struct Order {
    int oid, side, qty;      // side：+1 买，−1 卖
    long price;              // 限价
    int sent;                // 发出的时间步
    State state = State::NEW;
};

struct Limits {
    int max_qty = 10;        // 单笔最大数量
    int max_pos = 8;         // 最坏情况下的最大持仓（含在途订单）
    long band = 5;           // 限价偏离参考价的上限
    int max_orders = 3;      // 每 window 步最多下几笔
    int window = 10;
    long max_loss = -150;    // 盯市亏损到这里就熔断
};

struct System {
    Limits L;
    int expected_seq = 1, recover_at = -1, gap_seq = -1, recovered_at = -1, killed_at = -1, next_oid = 1;
    bool stale = false;
    long bid = 0, ask = 0, mid = 0, cash = 0;
    int pos = 0;
    double ema = 0.0;
    std::vector<Order> open_orders;
    std::vector<int> sent_times;
    int sent = 0, filled = 0, canceled = 0;
    std::map<std::string, int> rejects{{"qty", 0}, {"position", 0}, {"band", 0}, {"rate", 0}, {"stale", 0}, {"killed", 0}};

    // 行情处理：检查序号，缺口 → 不可信并请求快照，5 步后快照到达
    void on_market_data(int t, int seq, long m) {
        if (seq != expected_seq && !stale) {
            stale = true;
            gap_seq = expected_seq;
            recover_at = t + 5;
        }
        expected_seq = seq + 1;
        if (stale && t >= recover_at) { stale = false; recovered_at = t; }
        mid = m; bid = m - 1; ask = m + 1;
        ema = ema == 0.0 ? static_cast<double>(m) : ema + 0.01 * (static_cast<double>(m) - ema);
    }

    int pending() const {                                      // 在途订单如果全部成交，仓位会变多少
        int p = 0;
        for (const auto& o : open_orders) p += o.side * o.qty;
        return p;
    }

    // 下单前风控：返回拒绝原因，空字符串表示通过
    std::string risk_check(int t, int side, int qty, long price) const {
        if (killed_at >= 0) return "killed";
        if (stale) return "stale";
        if (qty <= 0 || qty > L.max_qty) return "qty";
        if (std::abs(pos + pending() + side * qty) > L.max_pos) return "position";
        if (std::labs(price - mid) > L.band) return "band";
        int recent = 0;
        for (int s : sent_times) recent += s > t - L.window;
        if (recent >= L.max_orders) return "rate";
        return "";
    }

    void send(int t, int side, int qty, long price) {
        const std::string reason = risk_check(t, side, qty, price);
        if (!reason.empty()) { ++rejects[reason]; return; }
        open_orders.push_back(Order{next_oid++, side, qty, price, t});
        sent_times.push_back(t);
        ++sent;
    }

    // 策略：均值回归，外加三个故意的 bug
    void strategy(int t) {
        if (killed_at >= 0) return;
        const int pend = pending();
        if (t == 1000) { send(t, 1, 500, ask); return; }                       // bug 1：胖手指
        if (t == 1200) {                                                      // bug 2：重复下单
            const int side = pos + pend >= 0 ? 1 : -1;
            send(t, side, 9, side > 0 ? ask : bid);
            return;
        }
        if (t == 1500) { send(t, 1, 1, ask + 100); return; }                   // bug 3：价格单位错
        const int raw = static_cast<int>(std::nearbyint(2.0 * (static_cast<double>(mid) - ema)));
        const int target = -std::max(-5, std::min(5, raw));
        const int diff = target - (pos + pend);
        if (std::abs(diff) >= 3) {
            const int side = diff > 0 ? 1 : -1;
            send(t, side, std::abs(diff), side > 0 ? ask : bid);
        }
    }

    // 模拟交易所：上一步及更早发出的订单在这一步到达，按当前盘口撮合 IOC
    void exchange(int t) {
        std::vector<Order> still;
        for (auto& o : open_orders) {
            if (o.sent >= t) { still.push_back(o); continue; }
            const bool marketable = o.side > 0 ? o.price >= ask : o.price <= bid;
            if (marketable && !stale) {
                const long px = o.side > 0 ? ask : bid;
                pos += o.side * o.qty;
                cash -= o.side * o.qty * px;
                o.state = State::FILLED;
                ++filled;
            } else {
                o.state = State::CANCELED;
                ++canceled;
            }
        }
        open_orders = still;
    }

    long pnl() const { return cash + pos * mid; }

    // 熔断：撤掉在途订单，发只减仓的平仓单，之后不再交易
    void kill_switch(int t) {
        if (killed_at >= 0 || pnl() > L.max_loss) return;
        killed_at = t;
        canceled += static_cast<int>(open_orders.size());
        open_orders.clear();
        if (pos != 0) {
            const int side = pos > 0 ? -1 : 1;
            const long px = side > 0 ? ask + L.band : bid - L.band;
            open_orders.push_back(Order{next_oid++, side, std::abs(pos), px, t});
            ++sent;
        }
    }
};

int main() {
    int n, trend;
    uint64_t seed;
    if (!(std::cin >> n >> seed >> trend)) return 1;
    const auto msgs = make_feed(n, seed, trend != 0);
    System s;
    for (int t = 1; t <= n; ++t) {                          // 每一步：行情 → 撮合 → 熔断检查 → 策略
        const auto it = msgs.find(t);
        if (it != msgs.end()) s.on_market_data(t, t, it->second);
        s.exchange(t);
        s.kill_switch(t);
        s.strategy(t);
    }
    std::printf("sent %d filled %d canceled %d rej_qty %d rej_pos %d rej_band %d rej_rate %d rej_stale %d rej_killed %d "
                "gap_seq %d recovered %d killed %d pos %d pnl %ld\n",
                s.sent, s.filled, s.canceled, s.rejects["qty"], s.rejects["position"], s.rejects["band"], s.rejects["rate"],
                s.rejects["stale"], s.rejects["killed"], s.gap_seq, s.recovered_at, s.killed_at, s.pos, s.pnl());
    return 0;
}
