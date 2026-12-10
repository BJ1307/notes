// 第 53 题：generator vs list 在 C++17 里的对应物。输入一行：模式
//   trace       读 → 只留偶数 → 平方 → 取前 2 个：一次全算完（vector）vs 用到才算（"拉"式的 next()），打印事件顺序
//   fib K       无限的斐波那契"生成器"：一个带状态的对象 + next()，取前 K 个
//   bench N     对 0..N-1 的平方求和：先存进 vector 再加 vs 惰性的迭代器边算边加；时间和内存
//   once        单遍迭代器（从流里读）只能遍历一次 vs 容器能反复遍历
#include <chrono>     // 计时
#include <cstdio>
#include <iostream>
#include <iterator>   // std::istream_iterator：从输入流里逐个读的"单遍"迭代器
#include <numeric>    // std::accumulate（once 模式里求和）
#include <sstream>    // std::istringstream：把字符串当成输入流
#include <string>
#include <vector>

// ---------- 1. 流水线 ----------
std::vector<std::string> logv;                          // 事件记录

// 惰性版：每一层都有一个 next(out)，返回 false 表示"没有了"（相当于 Python 的 StopIteration）
struct Reader {
    const std::vector<int>& data;
    std::size_t i = 0;
    bool next(int& out) {
        if (i == data.size()) return false;
        out = data[i++];
        logv.push_back("读 " + std::to_string(out));
        return true;
    }
};
struct KeepEven {
    Reader& src;
    bool next(int& out) {
        int x;
        while (src.next(x)) {                              // 向上一层要一个
            const bool ok = x % 2 == 0;
            logv.push_back("查 " + std::to_string(x) + (ok ? "✓" : "✗"));
            if (ok) { out = x; return true; }              // 找到一个偶数就交出去，暂停
        }
        return false;
    }
};
struct Square {
    KeepEven& src;
    bool next(int& out) {
        int x;
        if (!src.next(x)) return false;
        out = x * x;
        logv.push_back("平方 " + std::to_string(x) + "→" + std::to_string(out));
        return true;
    }
};

void print_log(const char* name) {
    std::printf("%s:", name);
    for (const auto& e : logv) std::printf(" %s;", e.c_str());
    std::printf("\n");
    logv.clear();
}

void trace() {
    const std::vector<int> data{1, 2, 3, 4, 5, 6, 7, 8};
    // 一次全算完：每一层先把整批结果存进一个 vector
    std::vector<int> a, b, c;
    for (int x : data) { logv.push_back("读 " + std::to_string(x)); a.push_back(x); }
    for (int x : a) {
        const bool ok = x % 2 == 0;
        logv.push_back("查 " + std::to_string(x) + (ok ? "✓" : "✗"));
        if (ok) b.push_back(x);
    }
    for (int x : b) { logv.push_back("平方 " + std::to_string(x) + "→" + std::to_string(x * x)); c.push_back(x * x); }
    for (int k = 0; k < 2; ++k) logv.push_back("取 " + std::to_string(c[k]));
    print_log("eager");
    // 用到才算：只向最外层要 2 次
    Reader r{data};
    KeepEven f{r};
    Square s{f};
    int y;
    for (int k = 0; k < 2 && s.next(y); ++k) logv.push_back("取 " + std::to_string(y));
    print_log("lazy");
}

// ---------- 2. 无限序列 ----------
struct Fib {
    unsigned long long a = 0, b = 1;                     // 状态就是两个数：生成器"暂停"时保存的局部变量
    unsigned long long next() { const auto v = a; const auto t = a + b; a = b; b = t; return v; }
};

// ---------- 3. 惰性的"平方序列"：一个能用在 range-for 里的类，元素现算、不存 ----------
class Squares {
public:
    explicit Squares(long long n) : n_(n) {}
    struct iterator {                                    // range-for 只需要 *、++、!= 三个操作
        long long i;
        long long operator*() const { return i * i; }   // 解引用时才计算
        iterator& operator++() { ++i; return *this; }
        bool operator!=(const iterator& o) const { return i != o.i; }
    };
    iterator begin() const { return {0}; }
    iterator end() const { return {n_}; }
private:
    long long n_;
};

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void bench(long long n) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<long long> v;
    v.reserve(static_cast<std::size_t>(n));
    for (long long i = 0; i < n; ++i) v.push_back(i * i);            // 先全部算出来存着
    unsigned long long s1 = 0;                                       // 无符号：溢出时按 2^64 取模，行为有定义
    for (long long x : v) s1 += static_cast<unsigned long long>(x);
    const double t_vec = ms_since(t0);
    const std::size_t bytes_vec = v.capacity() * sizeof(long long);

    t0 = std::chrono::steady_clock::now();
    unsigned long long s2 = 0;
    for (long long x : Squares(n)) s2 += static_cast<unsigned long long>(x);                          // 边算边加，从不存整个序列
    const double t_lazy = ms_since(t0);
    std::printf("n %lld vector_ms %.3f lazy_ms %.3f vector_bytes %zu lazy_bytes %zu sum_equal %d\n",
                n, t_vec, t_lazy, bytes_vec, sizeof(Squares), static_cast<int>(s1 == s2));
}

void once() {
    std::istringstream in("3 1 4 1 5");
    std::istream_iterator<int> it(in), end;              // 从流里读：读过的就没了，和生成器一样只能走一遍
    std::vector<int> first(it, end);
    std::istream_iterator<int> it2(in);
    std::vector<int> second(it2, end);
    std::printf("流第一次读到 %zu 个，第二次读到 %zu 个\n", first.size(), second.size());
    const std::vector<int> v{3, 1, 4, 1, 5};             // 容器：想遍历几次都行
    std::printf("vector 第一次求和 %d，第二次求和 %d\n", std::accumulate(v.begin(), v.end(), 0), std::accumulate(v.begin(), v.end(), 0));
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "trace") trace();
    else if (mode == "fib") {
        int k; std::cin >> k;
        Fib g;
        for (int i = 0; i < k; ++i) std::printf("%llu ", g.next());
        std::printf("\n");
    } else if (mode == "bench") {
        long long n; std::cin >> n;
        bench(n);
    } else if (mode == "once") once();
    return 0;
}
