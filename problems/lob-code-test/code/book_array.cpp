// 拓展：用数组按价格直接寻址，代替 std::map。只输出题目要求的字段，和 book_exam.cpp 逐行相同。
// 假设：价格是整数，全天都落在第一笔价格附近 ±HALF 的范围里（这份数据一天只跨几百）。
#include <cstdio>
#include <unordered_map>
#include <utility>
#include <vector>
using ll = long long;

constexpr ll HALF = 1 << 15;                     // 数组覆盖 [base − HALF, base + HALF)

struct Side {
    std::vector<ll> qty = std::vector<ll>(2 * HALF, 0);   // 下标 = 价格 − base + HALF，值 = 这一档的总量
    int dir;                                     // 往“更差”的方向走一步，下标怎么变：买方 −1（价格变低），卖方 +1（价格变高）
    ll best = -1;                                // 最优档的下标；−1 表示这一边是空的
    ll levels = 0;                               // 非空档的个数
    explicit Side(int d) : dir(d) {}
    bool better(ll i, ll j) const { return dir < 0 ? i > j : i < j; }   // 下标 i 的价格比 j 更好吗
    void bump(ll i, ll dq) {
        bool was_empty = (qty[i] == 0);
        qty[i] += dq;
        if (was_empty) {                         // 新的一档
            ++levels;
            if (best < 0 or better(i, best)) best = i;
        } else if (qty[i] == 0) {                // 这一档被删空
            --levels;
            if (levels == 0) best = -1;
            else if (i == best) while (qty[best] == 0) best += dir;   // 往更差的方向找下一个非空档
        }
    }
    void print(ll base) const {                  // 从最优档往差的方向走，输出前 5 个非空档
        int n = 0;
        for (ll i = best; best >= 0 and n < 5 and n < levels; i += dir)
            if (qty[i] != 0) { std::printf(",%lld,%lld", i + base - HALF, qty[i]); ++n; }
        for (; n < 5; ++n) std::printf(",0,0");
    }
};

int main() {
    Side side[2] = {Side(-1), Side(+1)};         // side[0] 买、side[1] 卖
    std::unordered_map<ll, std::pair<ll, ll>> ord[2];   // 编号 -> (下标, 数量)
    char hdr[128];
    if (std::scanf("%127s", hdr) != 1) return 0;
    std::printf("timestamp,price,side");
    for (int k = 0; k < 5; ++k) std::printf(",bp%d,bq%d", k, k);
    for (int k = 0; k < 5; ++k) std::printf(",ap%d,aq%d", k, k);
    std::printf("\n");
    ll t, id, p, q, base = -1;
    char s, a;
    while (std::scanf("%lld,%c,%c,%lld,%lld,%lld", &t, &s, &a, &id, &p, &q) == 6) {
        if (base < 0) base = p;                  // 第一笔价格当基准
        int k = (s == 'a');
        if (a != 'a') {                          // 删除或修改：先整张撤下
            auto [oi, oq] = ord[k][id];
            side[k].bump(oi, -oq);
            ord[k].erase(id);
        }
        if (a != 'd') {                          // 新增或修改：挂上
            ll i = p - base + HALF;
            ord[k][id] = {i, q};
            side[k].bump(i, q);
        }
        std::printf("%lld,%lld,%c", t, p, s);
        side[0].print(base);
        side[1].print(base);
        std::printf("\n");
    }
}
