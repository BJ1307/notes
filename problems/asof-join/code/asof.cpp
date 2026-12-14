// 第 80 题：as-of join（C++17，只用标准库）。
// 表的每一行：时间戳 + 若干字符串列。查询 (t0, {列号: 值, …})：返回时间戳 ≤ t0、这些列都相等的最新一行。
// 做法：按"查询用到的列的集合"懒惰地建索引，键 = 这些列的值拼起来，值 = 按 (时间戳, 行号) 排好序的数组；
//       查询 = 一次哈希 + 一次二分，O(log n)。
// 用法（stdin，每行一条命令）：
//   ROW ts v0 v1 ...                 插入一行
//   QRY t0 k c1 x1 ... ck xk          查询，输出行号和内容，没有就输出 NONE
//   BENCH n q seed shuffle            生成和 Python 相同的随机数据，索引版和暴力版对拍并计时
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct Row {
    int64_t ts;
    std::vector<std::string> cols;
};

using Condition = std::vector<std::pair<int, std::string>>;    // (列号, 要求的值)

class AsofTable {
public:
    void insert(Row r) {                                       // 按值传进来，再 move 进去：调用方传临时对象时零拷贝
        const size_t i = rows_.size();
        rows_.push_back(std::move(r));
        const Row& row = rows_.back();
        for (auto& [colset, index] : indices_) {               // 结构化绑定（C++17）：更新每个已建好的索引
            auto& lst = index[key(row.cols, colset)];
            const Entry e{row.ts, i};
            if (lst.empty() or lst.back().first <= row.ts)
                lst.push_back(e);                              // 时间递增到达：O(1) 追加
            else
                lst.insert(std::upper_bound(lst.begin(), lst.end(), e), e);   // 乱序：插到正确位置
        }
    }

    std::optional<size_t> query(int64_t t0, Condition eq) {    // 找不到时返回 std::nullopt
        std::sort(eq.begin(), eq.end());
        std::vector<int> colset;
        std::vector<std::string> vals;
        for (auto& [c, v] : eq) {
            colset.push_back(c);
            vals.push_back(v);
        }
        auto it = indices_.find(colset);
        if (it == indices_.end()) it = build(colset);          // 第一次用到这组列：建索引
        auto found = it->second.find(join(vals));
        if (found == it->second.end()) return std::nullopt;
        const auto& lst = found->second;
        // 第一个 (ts, 行号) > (t0, 最大) 的位置，它前面一个就是最后一个 ts ≤ t0 的
        auto pos = std::upper_bound(lst.begin(), lst.end(), Entry{t0, std::numeric_limits<size_t>::max()});
        if (pos == lst.begin()) return std::nullopt;
        return std::prev(pos)->second;
    }

    const Row& row(size_t i) const { return rows_[i]; }
    size_t size() const { return rows_.size(); }

private:
    using Entry = std::pair<int64_t, size_t>;                  // (时间戳, 行号)：时间相同时按插入顺序
    using Index = std::unordered_map<std::string, std::vector<Entry>>;

    static std::string join(const std::vector<std::string>& vals) {
        std::string k;
        for (const auto& v : vals) {
            k += v;
            k += '\x1f';                                       // 分隔符，避免 "AB"+"C" 和 "A"+"BC" 撞键
        }
        return k;
    }
    static std::string key(const std::vector<std::string>& cols, const std::vector<int>& colset) {
        std::vector<std::string> vals;
        for (int c : colset) vals.push_back(cols[static_cast<size_t>(c)]);
        return join(vals);
    }
    std::map<std::vector<int>, Index>::iterator build(const std::vector<int>& colset) {
        Index index;
        for (size_t i = 0; i < rows_.size(); ++i) index[key(rows_[i].cols, colset)].emplace_back(rows_[i].ts, i);
        for (auto& kv : index) std::sort(kv.second.begin(), kv.second.end());
        return indices_.emplace(colset, std::move(index)).first;
    }

    std::vector<Row> rows_;
    std::map<std::vector<int>, Index> indices_;                // 列集合 → 索引
};

// 暴力版：从头扫到尾，O(n)，用来对拍
std::optional<size_t> brute(const std::vector<Row>& rows, int64_t t0, const Condition& eq) {
    std::optional<size_t> best;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].ts > t0) continue;
        bool ok = true;
        for (const auto& [c, v] : eq) ok = ok and rows[i].cols[static_cast<size_t>(c)] == v;
        if (ok and (!best or rows[i].ts >= rows[*best].ts)) best = i;
    }
    return best;
}

std::vector<double> uniforms01(uint64_t seed, size_t n) {
    std::vector<double> u(n);
    uint64_t s = seed;
    for (auto& v : u) {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        v = static_cast<double>(z >> 11) * std::ldexp(1.0, -53);
    }
    return u;
}

void bench(size_t n, size_t q, uint64_t seed, double shuffle) {
    const std::vector<std::string> sym{"AAPL", "MSFT", "NVDA", "AMZN", "META"}, ven{"NYSE", "NASDAQ", "BATS", "IEX"}, side{"B", "S"};
    auto u = uniforms01(seed, 6 * n);
    std::vector<Row> rows;
    int64_t ts = 0;
    for (size_t i = 0; i < n; ++i) {                           // 和 Python 的 random_rows 一样
        const double* w = &u[6 * i];
        ts += static_cast<int64_t>(w[0] * 10);
        const int64_t t = (w[5] >= shuffle) ? ts : std::max<int64_t>(0, ts - static_cast<int64_t>(w[4] * 200));
        rows.push_back({t, {sym[static_cast<size_t>(w[1] * 5)], ven[static_cast<size_t>(w[2] * 4)], side[static_cast<size_t>(w[3] * 2)],
                            std::to_string(100 * (1 + static_cast<int>(w[4] * 5)))}});
    }
    const int64_t t_max = rows.back().ts + 50;
    auto v = uniforms01(seed + 1, 6 * q);
    std::vector<std::pair<int64_t, Condition>> queries;
    for (size_t j = 0; j < q; ++j) {                           // 和 Python 的 random_queries 一样
        const double* w = &v[6 * j];
        const int kind = static_cast<int>(w[1] * 3);
        Condition eq{{0, sym[static_cast<size_t>(w[2] * 5)]}};
        if (kind == 1) eq.emplace_back(1, ven[static_cast<size_t>(w[3] * 4)]);
        if (kind == 2) eq.emplace_back(2, side[static_cast<size_t>(w[4] * 2)]);
        queries.emplace_back(static_cast<int64_t>(w[0] * static_cast<double>(t_max)), eq);
    }
    using clk = std::chrono::steady_clock;
    auto t1 = clk::now();
    AsofTable table;
    for (const auto& r : rows) table.insert(r);
    for (int cs = 0; cs < 3; ++cs) table.query(0, cs == 0 ? Condition{{0, "AAPL"}} : Condition{{0, "AAPL"}, {cs, "x"}});   // 先把三种索引建好
    auto t15 = clk::now();
    uint64_t ci = 0, none = 0;
    for (const auto& [t0, eq] : queries) {
        auto r = table.query(t0, eq);
        ci += r ? *r + 1 : 0;
        none += !r;
    }
    auto t2 = clk::now();
    uint64_t cb = 0;
    for (const auto& [t0, eq] : queries) {
        auto r = brute(rows, t0, eq);
        cb += r ? *r + 1 : 0;
    }
    auto t3 = clk::now();
    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    std::printf("checksum_indexed %llu checksum_brute %llu none %llu ms_indexed %.3f ms_brute %.3f ms_build %.3f ms_query %.3f\n",
                static_cast<unsigned long long>(ci), static_cast<unsigned long long>(cb), static_cast<unsigned long long>(none),
                ms(t2 - t1), ms(t3 - t2), ms(t15 - t1), ms(t2 - t15));
}

int main() {
    AsofTable table;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        if (!(in >> cmd)) continue;
        if (cmd == "ROW") {
            Row r;
            in >> r.ts;
            for (std::string v; in >> v;) r.cols.push_back(v);
            table.insert(std::move(r));
        } else if (cmd == "QRY") {
            int64_t t0;
            int k;
            in >> t0 >> k;
            Condition eq(static_cast<size_t>(k));
            for (auto& [c, v] : eq) in >> c >> v;
            if (auto r = table.query(t0, eq)) {                // if 里带初始化（C++17）
                std::printf("%zu ts=%lld", *r, static_cast<long long>(table.row(*r).ts));
                for (const auto& v : table.row(*r).cols) std::printf(" %s", v.c_str());
                std::printf("\n");
            } else {
                std::printf("NONE\n");
            }
        } else if (cmd == "BENCH") {
            size_t n, q;
            uint64_t seed;
            double shuffle;
            in >> n >> q >> seed >> shuffle;
            bench(n, q, seed, shuffle);
        }
    }
    return 0;
}
