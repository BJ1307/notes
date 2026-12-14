// Part 1（考场最简洁版）：只维护"每个价位的总量"，输出题目要求的最少字段。
// 编译：g++ -std=c++17 -O2 book_exam.cpp -o book_exam      运行：./book_exam < in.csv > out.csv
#include <bits/stdc++.h>
using namespace std;
using ll = long long;

int main() {
    map<ll, ll, greater<ll>> bid;                // 买方：价格 -> 总量，高价在前
    map<ll, ll> ask;                             // 卖方：价格 -> 总量，低价在前
    unordered_map<ll, pair<ll, ll>> ord[2];      // ord[0] 买、ord[1] 卖：编号 -> (价格, 数量)

    char hdr[128];
    if (scanf("%127s", hdr) != 1) return 0;      // 跳过表头
    printf("timestamp,price,side");
    for (int k = 0; k < 5; ++k) printf(",bp%d,bq%d", k, k);
    for (int k = 0; k < 5; ++k) printf(",ap%d,aq%d", k, k);
    printf("\n");

    ll t, id, p, q;
    char s, a;
    while (scanf("%lld,%c,%c,%lld,%lld,%lld", &t, &s, &a, &id, &p, &q) == 6) {
        int k = (s == 'a');
        auto bump = [&](ll px, ll dq) {          // 价位 px 的总量加 dq；减到 0 就删掉这一档
            if (k) { if ((ask[px] += dq) == 0) ask.erase(px); }
            else   { if ((bid[px] += dq) == 0) bid.erase(px); }
        };
        if (a != 'a') {                          // 删除或修改：先把这张单原来的数量整张撤掉
            auto [op, oq] = ord[k][id];
            bump(op, -oq);
            ord[k].erase(id);
        }
        if (a != 'd') {                          // 新增或修改：按新价格、新数量挂上
            ord[k][id] = {p, q};
            bump(p, q);
        }
        printf("%lld,%lld,%c", t, p, s);
        auto dump = [](auto& m) {                // 前 5 档；不够的补 ",0,0"
            int n = 0;
            for (auto it = m.begin(); it != m.end() and n < 5; ++it, ++n) printf(",%lld,%lld", it->first, it->second);
            for (; n < 5; ++n) printf(",0,0");
        };
        dump(bid);
        dump(ask);
        printf("\n");
    }
}
