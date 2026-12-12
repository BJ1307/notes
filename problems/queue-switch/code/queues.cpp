// 100 人换队的四个均衡阈值，全部用整数比较（把分数乘上公分母），避免浮点误差。
// 用法：queues n     输出：main s / switchback m / half_keep s / half_back s / unlimited s
// s：前 s 人不动；m：第二队最后 m 人换回。无差异时选择不动。
#include <cstdio>
#include <cstdlib>
#include <functional>

typedef long long ll;
int n;

// 阈值策略的均衡：最前面的换队者（第 s+1 位）严格愿意换，最后一个不动的人（第 s 位）不愿意换。
// better(s, i)：前 s 人不动时，第 i 位（i = s+1）换队是否严格好于不动。
// 最后一个不动的人：把他也算作换队者（前 s−1 人不动），他换队不应严格更好。
int solve(std::function<bool(int, int)> better) {
    for (int s = 0; s < n; ++s) {
        bool front = better(s, s + 1);
        bool last = (s == 0) || !better(s - 1, s);
        if (front && last) return s;
    }
    return -1;
}

int main(int argc, char** argv) {
    n = argc > 1 ? std::atoi(argv[1]) : 100;
    // 主问题：换队后期望位置 (k+1)/2，k = n − s；严格更好：(k+1)/2 < i  ⇔  k + 1 < 2i
    int s0 = solve([](int s, int i) { return (n - s) + 1 < 2 * i; });
    std::printf("main %d\n", s0);
    // 追问 1：第一队 s0 人，第二队 k 人；最后 m 人换回，期望位置 s0 + (m+1)/2，对比第二队里的位置
    int k = n - s0, m = -1;
    for (int mm = 0; mm <= k && m < 0; ++mm) {
        bool front = mm == 0 || 2 * s0 + mm + 1 < 2 * (k - mm + 1);
        bool last = mm == k || 2 * s0 + mm + 2 >= 2 * (k - mm);
        if (front && last) m = mm;
    }
    std::printf("switchback %d\n", m);
    // 追问 2：A = n − s 人尝试；8 × 期望 = (A + 3) + 4 × 失败后的位置
    int s1 = solve([](int s, int i) { ll A = n - s; return (A + 3) + 4LL * i < 8LL * i; });
    std::printf("half_keep %d\n", s1);
    int s2 = solve([](int s, int i) { ll A = n - s; return (A + 3) + 4LL * (s + 1) + (A - 1) < 8LL * i; });
    std::printf("half_back %d\n", s2);
    // 追问 3：换队者平均位置 [h(h+1) − s(s+1)/2] / (n − s)，乘 2(n − s) 后比较
    int s3 = solve([](int s, int i) { ll h = n / 2; return 2 * h * (h + 1) - (ll)s * (s + 1) < 2LL * i * (n - s); });
    std::printf("unlimited %d\n", s3);
}
