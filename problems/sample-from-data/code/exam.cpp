// 考场版：按一组数的经验分布生成新数（逆分布函数 + 线性插值）。排序 O(n log n)，每个新数 O(1)。
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace std;

vector<double> sampleLike(vector<double> x, size_t m, uint64_t seed) {
    if (x.empty()) throw invalid_argument("empty data");
    sort(x.begin(), x.end());                                    // x[0] ≤ … ≤ x[n−1] 放在分位数 0, 1/(n−1), …, 1
    if (x.size() == 1) return vector<double>(m, x[0]);
    mt19937_64 gen(seed);
    uniform_real_distribution<double> U(0.0, 1.0);               // [0, 1)
    vector<double> out(m);
    for (auto& v : out) {
        const double pos = U(gen) * (x.size() - 1);              // [0, n − 1)
        const size_t i = static_cast<size_t>(pos);
        v = x[i] + (pos - i) * (x[i + 1] - x[i]);                // 相邻两个之间线性插值
    }
    return out;
}

int main() {                                                     // 测试用：n m seed，然后 n 个数
    size_t n, m; uint64_t seed; cin >> n >> m >> seed;
    vector<double> x(n);
    for (auto& v : x) cin >> v;
    for (double v : sampleLike(x, m, seed)) printf("%.12g\n", v);
}
