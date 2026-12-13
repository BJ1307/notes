// 20 台老虎机：模拟“从 20 号往下、每台最多试 k 次、吐钱就一直投”的策略。
// 用法：slots T trials    输出：每个 k 的平均每次收益（模拟），以及最好的 k
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    long T = argc > 1 ? std::atol(argv[1]) : 10000;
    int trials = argc > 2 ? std::atoi(argv[2]) : 20000;
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> U(0, 1);
    int bestK = 0; double bestV = -1e9;
    for (int k = 2; k <= 20; k += 2) {
        double tot = 0;
        for (int t = 0; t < trials; ++t) {
            bool good[21];
            for (int N = 1; N <= 20; ++N) good[N] = U(rng) < 0.5;     // 每台一半好
            long used = 0; double prof = 0; int found = 0;
            for (int N = 20; N >= 1 && !found && used < T; --N)
                for (int j = 0; j < k && used < T; ++j) {
                    ++used; prof -= 1;
                    if (good[N] && U(rng) < 0.5) { prof += N; found = N; break; }
                }
            if (found) prof += (T - used) * (found / 2.0 - 1);         // 之后一直投它，用期望代替
            tot += prof;
        }
        double avg = tot / trials / T;
        std::printf("k %d %.4f\n", k, avg);
        if (avg > bestV) { bestV = avg; bestK = k; }
    }
    std::printf("best %d\n", bestK);
}
