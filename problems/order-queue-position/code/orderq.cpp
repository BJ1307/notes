// 第 66 题：订单队列 Put / Delete / Modify / Query，全部 O(log n)（C++17，只用标准库）。
// 用法（stdin）：
//   一行一个命令：PUT id qty | DEL id [qty] | MOD id qty | QRY id   → 每个 QRY 输出"前面的笔数 前面的数量"
//   或者：BENCH N SEED   随机执行 N 个操作，报告每个操作的平均用时
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// 树状数组：tree[i] 存 a[i − lowbit(i) + 1 .. i] 的和，下标从 1 开始
class Fenwick {
    std::vector<long long> tree_{0};   // tree_[0] 不用
public:
    long long prefix(size_t i) const {              // a[1] + … + a[i]
        long long s = 0;
        for (; i > 0; i -= i & (~i + 1)) s += tree_[i];   // i & (−i)：最低位的 1
        return s;
    }
    void add(size_t i, long long d) {               // a[i] += d
        for (; i < tree_.size(); i += i & (~i + 1)) tree_[i] += d;
    }
    void append(long long v) {                      // 末尾加 a[n+1] = v，O(log n)
        const size_t i = tree_.size();
        const size_t low = i & (~i + 1);
        tree_.push_back(v + prefix(i - 1) - prefix(i - low));   // 覆盖 (i − low, i] 的和
    }
};

class OrderQueue {
    std::unordered_map<std::string, size_t> slot_;  // id → 座位号（从 1 开始，永不复用）
    std::vector<long long> qty_;                    // 座位号 − 1 → 当前数量
    Fenwick cnt_, sum_;                             // 每个座位"活着吗"和"数量"
public:
    void put(const std::string& id, long long q) {
        if (!slot_.emplace(id, qty_.size() + 1).second) throw std::invalid_argument("duplicate id");
        qty_.push_back(q);
        cnt_.append(1);
        sum_.append(q);
    }
    void erase(const std::string& id, long long q = -1) {   // q < 0 表示整笔删除
        auto it = slot_.find(id);
        if (it == slot_.end()) throw std::out_of_range("unknown id");
        const size_t i = it->second;
        long long& cur = qty_[i - 1];
        if (q < 0 || q >= cur) {                    // 整笔删除
            sum_.add(i, -cur);
            cnt_.add(i, -1);
            cur = 0;
            slot_.erase(it);
        } else {                                    // 部分撤单：位置不变
            sum_.add(i, -q);
            cur -= q;
        }
    }
    void modify(const std::string& id, long long q) {
        if (q <= 0) { erase(id); return; }
        const size_t i = slot_.at(id);
        sum_.add(i, q - qty_[i - 1]);
        qty_[i - 1] = q;
    }
    std::pair<long long, long long> query(const std::string& id) const {
        const size_t i = slot_.at(id);
        return {cnt_.prefix(i - 1), sum_.prefix(i - 1)};
    }
};

uint64_t g_state;
uint64_t next_rand() {                              // splitmix64
    uint64_t z = (g_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void bench(long n, uint64_t seed) {
    g_state = seed;
    OrderQueue q;
    std::vector<std::string> alive;                 // 活着的 id，随机挑一个时用
    long long checksum = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (long k = 0; k < n; ++k) {
        const uint64_t r = next_rand() % 100;
        if (alive.empty() || r < 45) {
            std::string id(12, 'a');
            for (char& c : id) c = static_cast<char>('a' + next_rand() % 26);   // 随机字符串 id
            q.put(id, static_cast<long long>(1 + next_rand() % 100));
            alive.push_back(std::move(id));
        } else {
            const size_t j = next_rand() % alive.size();
            if (r < 60) {
                q.erase(alive[j]);
                alive[j] = std::move(alive.back());        // 交换到末尾再删，O(1)
                alive.pop_back();
            } else if (r < 75) {
                q.modify(alive[j], static_cast<long long>(1 + next_rand() % 100));
            } else {
                checksum += q.query(alive[j]).second;
            }
        }
    }
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / static_cast<double>(n);
    std::printf("bench ops %ld alive %zu ns_per_op %.0f checksum %lld\n", n, alive.size(), ns, checksum);
}

int main() {
    std::string line;
    OrderQueue q;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string op, id;
        in >> op;
        if (op == "BENCH") { long n; uint64_t s; in >> n >> s; bench(n, s); continue; }
        in >> id;
        long long x = -1;
        in >> x;                                    // DEL 和 QRY 可以没有第三个字段
        if (op == "PUT") q.put(id, x);
        else if (op == "DEL") q.erase(id, x);
        else if (op == "MOD") q.modify(id, x);
        else if (op == "QRY") { auto [c, s] = q.query(id); std::printf("%lld %lld\n", c, s); }
    }
    return 0;
}
