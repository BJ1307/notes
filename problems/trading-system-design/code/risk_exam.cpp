// 下单前风控：按“已有仓位 + 同方向在途订单全部成交”的最坏情况检查
#include <cstdlib>
#include <iostream>

enum class Reject { None, Killed, Stale, Qty, Position, Band, Rate };

const char* name(Reject r) {
    switch (r) {
        case Reject::None: return "pass";
        case Reject::Killed: return "killed";
        case Reject::Stale: return "stale";
        case Reject::Qty: return "qty";
        case Reject::Position: return "position";
        case Reject::Band: return "band";
        case Reject::Rate: return "rate";
    }
    return "?";
}

struct Limits {
    int max_qty = 10;      // 单笔上限
    int max_pos = 8;       // 最坏情况下的仓位上限
    long band = 5;         // 限价离参考价最多几个价位
    int max_orders = 3;    // 窗口内最多几笔
};

struct State {
    bool killed = false;
    bool book_stale = false;
    int pos = 0;            // 已成交的净仓位
    int pending_buy = 0;    // 在途买单的总数量
    int pending_sell = 0;   // 在途卖单的总数量
    int orders_in_window = 0;
};

Reject check(const Limits& L, const State& s, int side, int qty, long price, long ref) {
    if (s.killed) return Reject::Killed;
    if (s.book_stale) return Reject::Stale;
    if (qty <= 0 or qty > L.max_qty) return Reject::Qty;
    if (side > 0 && s.pos + s.pending_buy + qty > L.max_pos) return Reject::Position;
    if (side < 0 && s.pos - s.pending_sell - qty < -L.max_pos) return Reject::Position;
    if (std::labs(price - ref) > L.band) return Reject::Band;
    if (s.orders_in_window >= L.max_orders) return Reject::Rate;
    return Reject::None;
}

int main() {
    Limits L;
    int killed, stale, pos, pb, ps, win, side, qty;
    long price, ref;
    while (std::cin >> killed >> stale >> pos >> pb >> ps >> win >> side >> qty >> price >> ref) {
        State s{killed != 0, stale != 0, pos, pb, ps, win};
        std::cout << name(check(L, s, side, qty, price, ref)) << "\n";
    }
    return 0;
}
