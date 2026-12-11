// 第 96 题：一遍扫过数据，同时做 p 个单变量回归（C++17，只用标准库）。
// uni 模式：stdin 第一行 n p，之后每行 p 个特征和 1 个 y；输出每个特征的斜率和 t 统计量。
// bench 模式：比较“p 个单变量回归”和“累加 XᵀX”每处理一行要花多少时间。
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

struct Stream {
    size_t p, n = 0;
    double sy = 0, syy = 0;
    std::vector<double> sx, sxx, sxy;          // 每个特征只要三个累加器：内存 O(p)
    explicit Stream(size_t p_) : p(p_), sx(p_), sxx(p_), sxy(p_) {}
    void update(const double* x, double y) {
        ++n; sy += y; syy += y * y;
        for (size_t j = 0; j < p; ++j) {
            sx[j] += x[j]; sxx[j] += x[j] * x[j]; sxy[j] += x[j] * y;
        }
    }
    void result(size_t j, double& slope, double& t) const {
        const double cxx = sxx[j] - sx[j] * sx[j] / n;   // Σ(x − x̄)²
        const double cxy = sxy[j] - sx[j] * sy / n;      // Σ(x − x̄)(y − ȳ)
        const double cyy = syy - sy * sy / n;
        slope = cxy / cxx;
        const double r = cxy / std::sqrt(cxx * cyy);
        t = r * std::sqrt((n - 2.0) / (1.0 - r * r));
    }
};

static uint64_t s_state = 12345;
static double unif() {                          // splitmix64 → [0, 1)
    uint64_t z = (s_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return ((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
        const size_t p = 1000, chunk = 2000;
        std::vector<double> X(chunk * p), y(chunk);
        for (auto& v : X) v = unif() - 0.5;
        for (auto& v : y) v = unif() - 0.5;
        using clk = std::chrono::steady_clock;
        Stream st(p);
        const size_t rows_uni = 1000000;        // 一百万行：差不多是 10 年的分钟数据
        auto t0 = clk::now();
        for (size_t i = 0; i < rows_uni; ++i) st.update(&X[(i % chunk) * p], y[i % chunk]);
        const double sec_uni = std::chrono::duration<double>(clk::now() - t0).count();
        double s0, t0v; st.result(0, s0, t0v);
        std::vector<double> G(p * p, 0.0);       // XᵀX 的上三角
        const size_t rows_gram = 5000;
        t0 = clk::now();
        for (size_t i = 0; i < rows_gram; ++i) {
            const double* x = &X[(i % chunk) * p];
            for (size_t a = 0; a < p; ++a) {
                const double xa = x[a];
                double* g = &G[a * p];
                for (size_t b = a; b < p; ++b) g[b] += xa * x[b];
            }
        }
        const double sec_gram = std::chrono::duration<double>(clk::now() - t0).count();
        std::printf("p = %zu\n", p);
        std::printf("单变量回归：%zu 行 %.3f 秒，每行 %.2f 微秒（校验 %.3e）\n", rows_uni, sec_uni, 1e6 * sec_uni / rows_uni, s0);
        std::printf("累加 XᵀX：  %zu 行 %.3f 秒，每行 %.2f 微秒（校验 %.3e）\n", rows_gram, sec_gram, 1e6 * sec_gram / rows_gram, G[1]);
        std::printf("每行的代价之比 %.0f 倍；一百万行的 XᵀX 约需 %.0f 秒\n", (sec_gram / rows_gram) / (sec_uni / rows_uni),
                    sec_gram / rows_gram * 1e6);
        return 0;
    }
    size_t n, p;
    std::cin >> n >> p;
    Stream st(p);
    std::vector<double> x(p);
    for (size_t i = 0; i < n; ++i) {            // 一行一行读，读完就丢：数据再大也放得下
        for (auto& v : x) std::cin >> v;
        double y; std::cin >> y;
        st.update(x.data(), y);
    }
    for (size_t j = 0; j < p; ++j) {
        double slope, t; st.result(j, slope, t);
        std::printf("%zu %.10f %.6f\n", j, slope, t);
    }
    return 0;
}
