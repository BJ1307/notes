// Zany dice 考场版（C++）：模拟 G 局，比较“轮流掷”“后验均值 + 探索奖励”和“事先知道答案”的平均总分。
// 用法：./zany_exam G c（G 是局数，c 是探索系数，默认 0.8）
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    const int G = argc > 1 ? std::atoi(argv[1]) : 1000, D = 20, T = 1000;
    const double c = argc > 2 ? std::atof(argv[2]) : 0.8;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::uniform_int_distribution<int> face(1, 10);
    double sum_rr = 0, sum_ucb = 0, sum_oracle = 0;
    for (int g = 0; g < G; ++g) {
        std::vector<int> n(D);
        std::vector<std::vector<int>> faces(D);
        std::vector<double> mu(D);
        for (int i = 0; i < D; ++i) {
            n[i] = (int)std::floor(3 * std::pow(1000.0 / 3, U(rng)));   // 面数在对数尺度上均匀
            faces[i].resize(n[i]);
            double s = 0;
            for (int& f : faces[i]) s += (f = face(rng));
            mu[i] = s / n[i];                                         // 这个骰子真实的均值
        }
        auto roll = [&](int i) { return faces[i][(int)(U(rng) * n[i])]; };
        sum_oracle += T * *std::max_element(mu.begin(), mu.end());
        for (int t = 0; t < T; ++t) sum_rr += roll(t % D);           // 轮流掷
        std::vector<double> k(D, 0), S(D, 0);
        for (int t = 0; t < T; ++t) {                                 // 后验均值 + 探索奖励
            int best = 0;
            double best_idx = -1e18, lg = std::log(std::max(T - t, 2));
            for (int i = 0; i < D; ++i) {
                double m = (5.5 * n[i] + S[i]) / (n[i] + k[i]);      // n 个“虚拟观测”，平均 5.5
                double v = 8.25 / (n[i] + k[i]);                      // 后验方差
                double idx = m + c * std::sqrt(v * lg);
                if (idx > best_idx) best_idx = idx, best = i;
            }
            int y = roll(best);
            k[best] += 1, S[best] += y, sum_ucb += y;
        }
    }
    std::printf("games=%d round_robin=%.1f ucb=%.1f oracle=%.1f\n", G, sum_rr / G, sum_ucb / G, sum_oracle / G);
}
