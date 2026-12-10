// 第 76 题：微观结构信号的线上计算（C++17，只用标准库）。
// 和 Python 版用同一个模拟器、同一串随机数；这里每来一个事件就 O(1) 地更新三个信号，正是交易系统里的写法。
// 用法（stdin）：
//   sim N SEED        模拟 N 个事件，输出价格移动次数、最后的买一价、市价单笔数，以及最后一个事件之后的三个信号
//   example           博客里的手算例子：book pressure、trade impulse、合起来的理论价
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

struct SplitMix {                                   // 和 Python 的 uniforms01 相同的随机数序列
    uint64_t s;
    double next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return static_cast<double>(z >> 11) * std::ldexp(1.0, -53);
    }
};

struct Book {                                       // 只有买一、卖一两个队列；卖一价 = 买一价 + 1
    long bid = 0, qb = 5, qa = 5;
};

// 每个事件之后 O(1) 更新的信号
template <int K>
class OnlineSignals {
public:
    void update(const Book& prev, const Book& now, int sign, long size) {
        imbalance_ = static_cast<double>(now.qb) / static_cast<double>(now.qb + now.qa) - 0.5;
        flow_ = 0.9 * flow_ + static_cast<double>(sign * size);          // 交易方向的指数加权
        const bool up = now.bid >= prev.bid, down = now.bid <= prev.bid;
        const double e = static_cast<double>((up ? now.qb : 0) - (down ? prev.qb : 0)
                                             - (down ? now.qa : 0) + (up ? prev.qa : 0));   // 这个事件的订单流失衡
        ofi_ += e - ring_[pos_];                    // 滚动窗口：加新的，减去 K 个事件之前的那个
        ring_[pos_] = e;
        pos_ = (pos_ + 1) % K;
    }
    double imbalance() const { return imbalance_; }
    double flow() const { return flow_; }
    double ofi() const { return ofi_; }

private:
    double imbalance_ = 0, flow_ = 0, ofi_ = 0;
    std::array<double, K> ring_{};                  // 最近 K 个 e，环形缓冲区
    int pos_ = 0;
};

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "example") {
        auto pressure = [](double bid, double bsz, double ask, double asz) { return (ask * bsz + bid * asz) / (bsz + asz); };
        const double bp0 = pressure(98.75, 10, 99.00, 5);              // 买一 10 手、卖一 5 手
        const double bp1 = pressure(98.75, 1, 99.00, 5);               // 卖单吃掉 9 手之后，买一只剩 1 手
        const double impulse = -1.0 * 0.25 * 9.0 / 15.0;              // 卖 9 手，平均挂单量 15，价差 0.25
        std::printf("pressure_before %.5f pressure_after %.5f impulse %.5f theo %.5f edge %.5f\n",
                    bp0, bp1, impulse, bp1 + impulse, 98.75 - (bp1 + impulse));
        return 0;
    }
    long n;
    uint64_t seed;
    std::cin >> n >> seed;
    SplitMix rng{seed};
    Book book;
    OnlineSignals<20> sig;
    int last = 1;
    long moves = 0, trades = 0;
    for (long t = 0; t < n; ++t) {
        double u[6];
        for (double& v : u) v = rng.next();          // 每个事件固定用 6 个随机数
        const Book prev = book;
        int move = 0, sign = 0;
        long size = 0;
        if (u[0] < 0.40) {                           // 限价单
            const long k = 1 + static_cast<long>(3 * u[3]);
            (u[1] < 0.5 ? book.qb : book.qa) += k;
        } else if (u[0] < 0.75) {                    // 撤单
            const long k = 1 + static_cast<long>(3 * u[3]);
            long& q = (u[1] < 0.5 ? book.qb : book.qa);
            q -= std::min(k, q);
            if (q == 0) move = (u[1] < 0.5 ? -1 : 1);
        } else {                                     // 市价单，方向有持续性
            sign = (u[1] < 0.7) ? last : (u[2] < 0.5 ? 1 : -1);
            last = sign;
            size = 1 + static_cast<long>(5 * u[3]);
            ++trades;
            long& q = (sign > 0 ? book.qa : book.qb);
            q -= std::min(size, q);
            if (q == 0) move = sign;
        }
        if (move != 0) {                             // 一侧被打光：价格移动一个 tick，两个队列重新抽
            book.bid += move;
            book.qb = 1 + static_cast<long>(8 * u[4]);
            book.qa = 1 + static_cast<long>(8 * u[5]);
            ++moves;
        }
        sig.update(prev, book, sign, size);
    }
    std::printf("moves %ld bid %ld trades %ld imbalance %.10f flow %.10f ofi %.1f\n",
                moves, book.bid, trades, sig.imbalance(), sig.flow(), sig.ofi());
    return 0;
}
