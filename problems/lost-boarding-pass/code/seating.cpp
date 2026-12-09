// 喝醉的第一位乘客：精确概率（按状态递推）和蒙特卡罗模拟。
#include <cstdio>
#include <random>
#include <utility>
#include <vector>
using namespace std;

// 第 k 位乘客坐到自己座位的概率（k = 1..n），按"唯一被占的座位 g"的分布递推，O(n^2)。
vector<double> exact_probs(int n) {
    vector<double> dist(n + 1, 1.0 / n), p(n + 1, 0.0);   // 第 1 位在 n 个座位里均匀挑
    dist[0] = 0.0;
    p[1] = dist[1];
    for (int i = 2; i <= n; ++i) {
        double bumped = dist[i];                           // 第 i 位的座位被占了
        p[i] = 1.0 - bumped;
        dist[i] = 0.0;
        int choices = 1 + (n - i);                         // 能挑的空座：座位 1 和 i+1..n
        dist[1] += bumped / choices;
        for (int g = i + 1; g <= n; ++g) dist[g] += bumped / choices;
    }
    return p;
}

// 模拟 trials 次，返回最后一位坐到自己座位的比例。
double simulate(int n, int trials, mt19937_64& rng) {
    vector<int> free_seats(n), pos(n + 1);
    int ok = 0;
    for (int t = 0; t < trials; ++t) {
        for (int s = 1; s <= n; ++s) { free_seats[s - 1] = s; pos[s] = s - 1; }
        int cnt = n;                                       // free_seats[0..cnt) 是空座
        auto take = [&](int s) {                           // O(1) 删掉座位 s：和最后一个空座交换
            int k = pos[s], last = free_seats[cnt - 1];
            free_seats[k] = last; pos[last] = k;
            pos[s] = -1; --cnt;
        };
        auto pick = [&]() { return free_seats[uniform_int_distribution<int>(0, cnt - 1)(rng)]; };
        take(pick());                                      // 第 1 位随便坐
        for (int i = 2; i < n; ++i) take(pos[i] >= 0 ? i : pick());
        ok += (free_seats[0] == n);
    }
    return (double)ok / trials;
}

int main() {
    int n = 100;
    vector<double> p = exact_probs(n);
    mt19937_64 rng(2026);
    printf("exact last = %.6f, passenger 99 = %.6f, simulated last = %.4f\n", p[n], p[n - 1], simulate(n, 200000, rng));
    return 0;
}
