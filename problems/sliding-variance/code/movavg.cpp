// Onsite 追问：Moving Average（C++17，只用标准库）。
// 输入第一行：count k   或   time T；之后每行一个“时间 数值”（count 模式时间可以随便给）。
// 每读一行输出当前的平均。
#include <cmath>
#include <cstdio>
#include <deque>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class MovingAverage {                       // 最近 k 个数（LeetCode 346）
    std::vector<double> buf;                // 环形缓冲区：一次分配，不再申请内存
    size_t i = 0, n = 0;
    double s = 0;
public:
    explicit MovingAverage(size_t k) : buf(k) { if (k == 0) throw std::invalid_argument("k = 0"); }
    double next(double x) {
        if (n == buf.size()) s -= buf[i]; else ++n;      // 满了才有最老的数出窗口
        buf[i] = x;
        s += x;
        if (++i == buf.size()) {
            i = 0;
            if (n == buf.size()) s = std::accumulate(buf.begin(), buf.end(), 0.0);   // 每圈重算，清掉舍入误差
        }
        return s / n;
    }
};

class TimeWindowMean {                      // 最近 T 时间内（时间不等间隔）
    double T, s = 0;
    std::deque<std::pair<double, double>> q;   // (时间, 数)
public:
    explicit TimeWindowMean(double T_) : T(T_) {}
    double add(double t, double x) {
        if (!q.empty() && t < q.back().first) throw std::invalid_argument("time goes backwards");
        q.emplace_back(t, x);
        s += x;
        while (q.front().first <= t - T) { s -= q.front().second; q.pop_front(); }  // 窗口 (t − T, t]
        return s / q.size();
    }
};

int main() {
    std::string mode;
    double param;
    std::cin >> mode >> param;
    MovingAverage ma(mode == "count" ? static_cast<size_t>(param) : 1);
    TimeWindowMean tw(param);
    double t, x;
    while (std::cin >> t >> x) std::printf("%.10f\n", mode == "count" ? ma.next(x) : tw.add(t, x));
    return 0;
}
