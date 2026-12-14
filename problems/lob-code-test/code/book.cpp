// Part 1（完整版）：读一天的逐单更新，逐行维护订单簿，每读一行输出一行：
//   题目要求的 timestamp, price, side 和买卖各 5 档的价格、总量，
//   外加 Part 2 要用的排队信息：最优档挂单笔数 nb0/na0、被删单的排队位置 pos、删掉的数量 rm_qty、是否删空最优档 cleared。
// 编译：g++ -std=c++17 -O2 book.cpp -o book
// 运行：./book < res_20190610.csv > book_20190610.csv
#include <cstdio>
#include <functional>
#include <iterator>
#include <list>
#include <map>
#include <unordered_map>

using i64 = long long;          // 价格、数量、编号都用 64 位整数（%lld 对应 long long）
constexpr int LEVELS = 5;       // 输出几档

struct Level {
    i64 qty = 0;                // 这个价位上所有挂单的数量之和
    std::list<i64> fifo;        // 这个价位上的挂单编号，按到达先后排，队首在前
};

struct Order {
    i64 price, qty;
    std::list<i64>::iterator where;   // 它在所属价位队伍里的位置，删除时不用从头找
};

struct Removal {                // 一次删除或减量留下的排队信息（Part 2 推断成交用）
    int pos = -1;               // 被删的单在最优档队伍里排第几（0 = 队首）；不在最优档、或不是删除/减量时为 -1
    i64 qty = 0;                // 删掉了多少
    bool cleared = false;       // 是否把最优档删空了
};

// 一边的订单簿。Better 决定哪个价格更好：买方用 std::greater（高价在前），卖方用 std::less（低价在前）。
template <class Better>
struct Side {
    std::map<i64, Level, Better> levels;     // 价格 -> 价位，按 Better 排好序：begin() 就是最优价
    std::unordered_map<i64, Order> orders;   // 编号 -> 订单（题目保证编号在同一天同一边唯一）

    void add(i64 id, i64 price, i64 qty) {
        Level& L = levels[price];            // 价位不存在时，operator[] 自动建一个空的
        L.qty += qty;
        L.fifo.push_back(id);                // 新单排到队尾
        orders[id] = {price, qty, std::prev(L.fifo.end())};
    }

    // 订单 id 的数量减少 dq；减到 0 就整张删掉。返回排队信息。
    Removal reduce(i64 id, i64 dq) {
        Removal r;
        Order& o = orders.at(id);
        auto it = levels.find(o.price);
        Level& L = it->second;
        bool at_best = (it == levels.begin());
        if (at_best) r.pos = (int)std::distance(L.fifo.begin(), o.where);
        r.qty = dq;
        L.qty -= dq;
        o.qty -= dq;
        if (o.qty == 0) {                    // 整张删掉：从队伍里摘下，再从字典里删
            L.fifo.erase(o.where);
            orders.erase(id);                // 从这里起 o 失效，后面不再用它
        }
        if (L.qty == 0) {                    // 这一档空了：整档删掉
            levels.erase(it);
            r.cleared = at_best;
        }
        return r;
    }

    Removal apply(char action, i64 id, i64 price, i64 qty) {
        if (action == 'a') { add(id, price, qty); return {}; }
        Order& o = orders.at(id);
        if (action == 'd') return reduce(id, o.qty);
        // 修改（假设，题目没规定，按常见交易所的规则）：
        if (price == o.price and qty == o.qty) return {};                      // 没有变化
        if (price == o.price and qty < o.qty) return reduce(id, o.qty - qty);  // 同价减量：保留排队位置
        reduce(id, o.qty);                   // 改价或加量：失去优先权，先整张撤下……
        add(id, price, qty);                 // ……再按新价格、新数量排到队尾
        return {};
    }

    // 输出最优 LEVELS 档，每档 ",价格,数量"；不够的档输出 ",0,0"（题目：空档数量记 0，价格随意）
    void print_top() const {
        int n = 0;
        for (auto it = levels.begin(); it != levels.end() and n < LEVELS; ++it, ++n)
            std::printf(",%lld,%lld", it->first, it->second.qty);
        for (; n < LEVELS; ++n) std::printf(",0,0");
    }

    i64 best_count() const {                 // 最优档上有几张单
        return levels.empty() ? 0 : (i64)levels.begin()->second.fifo.size();
    }
};

int main() {
    Side<std::greater<i64>> bids;            // 买方：价格从高到低
    Side<std::less<i64>> asks;               // 卖方：价格从低到高

    char header[128];
    if (std::scanf("%127s", header) != 1) return 0;   // 跳过表头（表头里没有空格，一个 %s 读完）
    std::printf("timestamp,price,side,action");
    for (int k = 0; k < LEVELS; ++k) std::printf(",bp%d,bq%d", k, k);
    for (int k = 0; k < LEVELS; ++k) std::printf(",ap%d,aq%d", k, k);
    std::printf(",nb0,na0,pos,rm_qty,cleared\n");

    i64 ts, id, price, qty;
    char side, action;
    while (std::scanf("%lld,%c,%c,%lld,%lld,%lld", &ts, &side, &action, &id, &price, &qty) == 6) {
        Removal r = (side == 'b') ? bids.apply(action, id, price, qty)
                                  : asks.apply(action, id, price, qty);
        std::printf("%lld,%lld,%c,%c", ts, price, side, action);
        bids.print_top();
        asks.print_top();
        std::printf(",%lld,%lld,%d,%lld,%d\n", bids.best_count(), asks.best_count(), r.pos, r.qty, (int)r.cleared);
    }
    return 0;
}
