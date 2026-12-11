// 考场版：订单队列。哈希表 id → 座位号；两棵树状数组记每个座位的笔数和数量。四个操作都是 O(log n)。
// 先问清楚：最多有多少笔 Put（给了上限就用固定大小的树状数组，最好写）；Delete 带数量时是部分撤单；
// Modify 成 0 算删除；id 不存在时怎么办（这里抛异常）。
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

struct BIT {                                         // 下标从 1 开始
    vector<long long> t;
    explicit BIT(size_t n) : t(n + 1, 0) {}
    void add(size_t i, long long d) { for (; i < t.size(); i += i & (~i + 1)) t[i] += d; }
    long long sum(size_t i) const { long long s = 0; for (; i > 0; i -= i & (~i + 1)) s += t[i]; return s; }   // 前 i 个之和
};

class OrderQueue {
    unordered_map<string, size_t> pos;               // id → 座位号（按 Put 的顺序 1, 2, 3, …，永不复用）
    vector<long long> qty;                           // 座位号 → 当前数量
    BIT cnt, vol;
    size_t next = 0;
    size_t at(const string& id) const {
        auto it = pos.find(id);
        if (it == pos.end()) throw out_of_range("unknown id " + id);
        return it->second;
    }
public:
    explicit OrderQueue(size_t maxPuts) : qty(maxPuts + 1), cnt(maxPuts), vol(maxPuts) {}
    void Put(const string& id, long long q) {
        if (pos.count(id)) throw invalid_argument("duplicate id " + id);
        if (next + 1 >= qty.size()) throw length_error("too many orders");
        size_t i = ++next;
        pos[id] = i; qty[i] = q;
        cnt.add(i, 1); vol.add(i, q);
    }
    void Delete(const string& id, long long q = -1) {   // q < 0 或 q ≥ 剩余：整笔删；否则部分撤单
        size_t i = at(id);
        if (q < 0 || q >= qty[i]) { cnt.add(i, -1); vol.add(i, -qty[i]); qty[i] = 0; pos.erase(id); }
        else { vol.add(i, -q); qty[i] -= q; }
    }
    void Modify(const string& id, long long q) {
        if (q <= 0) return Delete(id);
        size_t i = at(id);
        vol.add(i, q - qty[i]); qty[i] = q;          // 改量不改位置
    }
    pair<long long, long long> Query(const string& id) const {
        size_t i = at(id);
        return {cnt.sum(i - 1), vol.sum(i - 1)};     // 排在它前面的笔数、数量
    }
};

int main() {                                         // 测试用：maxPuts，然后每行 “PUT id q / DEL id q / MOD id q / QRY id”
    size_t cap; cin >> cap;
    OrderQueue book(cap);
    string op, id; long long q;
    while (cin >> op >> id) {
        if (op == "QRY") { auto [c, v] = book.Query(id); printf("%lld %lld\n", c, v); continue; }
        cin >> q;
        if (op == "PUT") book.Put(id, q); else if (op == "DEL") book.Delete(id, q); else book.Modify(id, q);
    }
}
