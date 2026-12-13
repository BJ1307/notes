// 吃蛋糕：模拟“某种口味领先 D 个就停、指定它”的策略，估计期望奖金。
// 用法：flavor 多数个数 少数个数 D 次数      输出 "D 平均奖金 平均吃几个"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 5) return 1;
    int M = std::atoi(argv[1]), m = std::atoi(argv[2]), D = std::atoi(argv[3]);
    long T = std::atol(argv[4]);
    std::mt19937_64 rng(11);
    double sumPay = 0, sumEat = 0;
    for (long t = 0; t < T; ++t) {
        int majLeft = M, minLeft = m, d = 0, eaten = 0;     // d = 多数口味领先少数口味的个数（我们看不见谁是多数，但对称）
        while (d < D && d > -D && majLeft + minLeft > 0) {
            std::uniform_int_distribution<int> pick(1, majLeft + minLeft);
            if (pick(rng) <= majLeft) { --majLeft; ++d; } else { --minLeft; --d; }
            ++eaten;
        }
        int pay = d >= D ? majLeft : (d <= -D ? minLeft : (majLeft > minLeft ? majLeft : minLeft));
        sumPay += 10.0 * pay; sumEat += eaten;
    }
    std::printf("%d %.4f %.4f\n", D, sumPay / T, sumEat / T);
}
