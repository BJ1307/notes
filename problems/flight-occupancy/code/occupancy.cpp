// 第 29 题：随机挑一位乘客，他所在航班的上座率期望（C++ 版，和 occupancy.py 一致）。
// 每行一种命令：
//   exact C                 → 离散情形的精确值 (2C+1)/(3C) 和直接求和的结果
//   sim flights seats seed  → 模拟：航班平均上座率、乘客平均上座率、再随机抽 10 万位乘客的平均
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace std;

int main() {
    char cmd[16];
    while (scanf("%15s", cmd) == 1) {
        if (!strcmp(cmd, "exact")) {
            long long C;
            if (scanf("%lld", &C) != 1) return 1;
            // Σ k² / (C·Σ k)，k = 0..C；用整数精确求和，最后再相除
            long long s1 = 0, s2 = 0;
            for (long long k = 0; k <= C; ++k) { s1 += k; s2 += k * k; }
            printf("%.15g %.15g\n", (double)s2 / (double)(C * s1), (2.0 * C + 1) / (3.0 * C));
        } else if (!strcmp(cmd, "sim")) {
            int flights, seats; unsigned seed;
            if (scanf("%d %d %u", &flights, &seats, &seed) != 3) return 1;
            mt19937_64 rng(seed);
            uniform_int_distribution<int> pick_k(0, seats);
            vector<int> k(flights);
            vector<long long> cum(flights);
            double occ_sum = 0, weighted = 0; long long total = 0;
            for (int i = 0; i < flights; ++i) {
                k[i] = pick_k(rng);                             // 这个航班有几位乘客
                double occ = (double)k[i] / seats;
                occ_sum += occ;                                 // 航班平均：每个航班算一次
                weighted += k[i] * occ;                         // 乘客平均：每位乘客算一次
                total += k[i];
                cum[i] = total;                                 // 前 i 个航班一共多少乘客（给乘客编号用）
            }
            // 真的随机抽乘客：在 [0, total) 里均匀抽一个编号，二分查找它属于哪个航班
            uniform_int_distribution<long long> pick_p(0, total - 1);
            double s = 0; const int m = 100000;
            for (int j = 0; j < m; ++j) {
                long long id = pick_p(rng);
                int lo = 0, hi = flights - 1;                   // 找第一个 cum > id 的航班
                while (lo < hi) { int mid = (lo + hi) / 2; if (cum[mid] > id) hi = mid; else lo = mid + 1; }
                s += (double)k[lo] / seats;
            }
            printf("%.6f %.6f %.6f\n", occ_sum / flights, weighted / total, s / m);
        }
    }
    return 0;
}
