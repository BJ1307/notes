// 第 28 题：单车道上 n 辆车最后的车队数（C++ 版，和 cars.py 一致）。
// 每行输入一种命令：
//   count n v1 … vn         → 车队数（v1 是最前面的车）
//   dist n                  → P(K = 1), …, P(K = n) 的精确值（第一类 Stirling 数 / n!），以及期望 H_n 和方差
//   mc n trials seed        → 蒙特卡罗：平均车队数和方差
//   fleet target n p1 s1 … → LeetCode 853：到达终点的车队数
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>
using namespace std;

// 从前往后扫：比前面所有车都慢的车开一个新车队
int count_groups(const vector<double>& v) {
    int groups = 0;
    double slowest = 1e300;
    for (double s : v)
        if (s < slowest) { ++groups; slowest = s; }
    return groups;
}

int main() {
    char cmd[16];
    while (scanf("%15s", cmd) == 1) {
        if (!strcmp(cmd, "count")) {
            int n; if (scanf("%d", &n) != 1) return 1;
            vector<double> v(n);
            for (auto& x : v) if (scanf("%lf", &x) != 1) return 1;
            printf("%d\n", count_groups(v));
        } else if (!strcmp(cmd, "dist")) {
            int n; if (scanf("%d", &n) != 1) return 1;
            // p[m] = P(K = m)。从 i − 1 辆车加到 i 辆车：新加的第 i 辆车放在最后面，
            // 它以概率 1/i 比前面所有车都慢（多一个车队），以概率 (i−1)/i 不是（车队数不变）。
            // 这就是 Stirling 数递推除以 i! 以后的形式，直接用概率算，不会溢出。
            vector<double> p(n + 1, 0.0);
            p[0] = 1.0;
            for (int i = 1; i <= n; ++i)
                for (int m = i; m >= 0; --m)
                    p[m] = (m > 0 ? p[m - 1] / i : 0.0) + p[m] * (i - 1.0) / i;
            double mean = 0, var = 0;
            for (int k = 1; k <= n; ++k) { mean += 1.0 / k; var += (1.0 / k) * (1 - 1.0 / k); }
            for (int m = 1; m <= n; ++m) printf("%.12g ", p[m]);
            printf("%.12g %.12g\n", mean, var);
        } else if (!strcmp(cmd, "mc")) {
            int n, trials; unsigned seed;
            if (scanf("%d %d %u", &n, &trials, &seed) != 3) return 1;
            mt19937_64 rng(seed);
            uniform_real_distribution<double> U(0.0, 1.0);
            double s = 0, s2 = 0;
            vector<double> v(n);
            for (int t = 0; t < trials; ++t) {
                for (auto& x : v) x = U(rng);
                int k = count_groups(v);
                s += k; s2 += (double)k * k;
            }
            double mean = s / trials;
            printf("%.6f %.6f\n", mean, (s2 - trials * mean * mean) / (trials - 1));
        } else if (!strcmp(cmd, "fleet")) {
            double target; int n;
            if (scanf("%lf %d", &target, &n) != 2) return 1;
            vector<pair<double, double>> cars(n);
            for (auto& c : cars) if (scanf("%lf %lf", &c.first, &c.second) != 2) return 1;
            sort(cars.rbegin(), cars.rend());                       // 位置从大到小：前面的车先处理
            int fleets = 0; double last = -1.0;
            for (auto& c : cars) {
                double t = (target - c.first) / c.second;           // 单独开到终点要多久
                if (t > last) { ++fleets; last = t; }               // 比前面的车队慢到：新车队
            }
            printf("%d\n", fleets);
        }
    }
    return 0;
}
