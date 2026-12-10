// 第 63 题：把 Python 里最慢的那个循环换成 C++，编译成共享库（.so），再用 ctypes 从 Python 调用。
// 编译：g++ -std=c++17 -O2 -shared -fPIC fastpath.cpp -o libfastpath.so
#include <cstddef>

extern "C" {   // 按 C 的方式导出函数名，Python 的 ctypes 才能按名字找到它

// x 指向 numpy 数组的内存（连续的 double），n 是长度；结果写进 out[0]（盈亏）和 out[1]（交易次数）
void path_pnl(const double* x, std::size_t n, double alpha, double k, double* out) {
    double m = x[0], entry = 0.0, pnl = 0.0, trades = 0.0;
    int pos = 0;
    for (std::size_t i = 1; i < n; ++i) {
        const double p = x[i];
        m += alpha * (p - m);
        if (pos == 0 && p > m + k) { pos = 1; entry = p; trades += 1.0; }
        else if (pos == 1 && p < entry - k) { pnl += p - entry; pos = 0; }
        else if (pos == 1 && p > entry) entry = p;
    }
    out[0] = pnl;
    out[1] = trades;
}

}
