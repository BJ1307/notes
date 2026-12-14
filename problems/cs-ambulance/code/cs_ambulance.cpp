// 第 334 题：验证“排队公式”这类特征。模拟 M/G/n 排队（泊松到达、对数正态任务时长、n 辆车、先到先服务），
// 和 Erlang C 公式（假设任务时长是指数分布）比较：来了要等的概率、平均等待时间。
// 用法：cs_ambulance 每小时呼叫数 平均任务分钟 车数 任务时长变异系数 模拟小时数
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <queue>
#include <random>
#include <vector>

// Erlang C：负载 a = λ/μ，n 个服务台，来了要等的概率
double erlang_c(double a, int n) {
    double s = 1, term = 1;
    for (int k = 1; k < n; ++k) { term *= a / k; s += term; }
    term *= a / n;
    double tail = term * n / (n - a);
    return tail / (s + tail);
}

int main(int argc, char** argv) {
    if (argc < 6) return 1;
    double lam = std::atof(argv[1]) / 60.0;                    // 每分钟到达率
    double ms = std::atof(argv[2]);                             // 平均任务时长（分钟）
    int n = std::atoi(argv[3]);
    double cv = std::atof(argv[4]);
    double horizon = std::atof(argv[5]) * 60.0;
    std::mt19937_64 rng(9);
    std::exponential_distribution<double> gap(lam);
    double sig = std::sqrt(std::log(1 + cv * cv)), mu = std::log(ms) - sig * sig / 2;   // 对数正态的参数
    std::lognormal_distribution<double> svc(mu, sig);
    // 每辆车下次空闲的时刻，用小顶堆；先到先服务时，新呼叫等到最早空闲的那辆车
    std::priority_queue<double, std::vector<double>, std::greater<double>> freeAt;
    for (int i = 0; i < n; ++i) freeAt.push(0.0);
    double t = 0, sumW = 0; long cnt = 0, waited = 0;
    while (t < horizon) {
        t += gap(rng);
        double f = freeAt.top(); freeAt.pop();
        double start = std::max(t, f);
        if (start > t) ++waited;
        sumW += start - t; ++cnt;
        freeAt.push(start + svc(rng));
    }
    double a = lam * ms, pc = erlang_c(a, n);
    std::printf("负载 a = %.1f 辆车，利用率 %.2f\n", a, a / n);
    std::printf("模拟：要等的比例 %.4f，平均等待 %.3f 分钟\n", double(waited) / cnt, sumW / cnt);
    std::printf("Erlang C：要等的概率 %.4f，平均等待 %.3f 分钟\n", pc, pc / (n / ms - lam));
}
