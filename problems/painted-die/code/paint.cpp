// 在空白骰子上画 S 个点：枚举所有画法，算“正好加到 10”的概率。
// 用法：paint S    输出：最好的画法和概率；最小的正概率和画法；概率为 0 的画法个数
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

int S;
double best = -1, minpos = 2;
std::vector<int> bestF, minF, cur;
int zeros = 0;

double phit(const std::vector<int>& faces) {         // f(s) = 非零面上 f(s+v) 的平均
    std::vector<int> nz;
    for (int v : faces) if (v > 0) nz.push_back(v);
    double f[11];
    for (int s = 10; s >= 0; --s) {
        if (s == 10) { f[s] = 1; continue; }
        double t = 0;
        for (int v : nz) t += s + v <= 10 ? f[s + v] : 0;
        f[s] = t / nz.size();
    }
    return f[0];
}

void rec(int left, int k, int maxv) {                 // 把 left 分成至多 k 份，从大到小
    if (k == 0) {
        if (left) return;
        double p = phit(cur);
        if (p > best) { best = p; bestF = cur; }
        if (p == 0) ++zeros;
        else if (p < minpos) { minpos = p; minF = cur; }
        return;
    }
    for (int v = std::min(maxv, left); v >= 0; --v) { cur.push_back(v); rec(left - v, k - 1, v); cur.pop_back(); }
}

void show(const char* name, double p, const std::vector<int>& F) {
    std::printf("%s %.8f", name, p);
    for (int v : F) if (v) std::printf(" %d", v);
    std::printf("\n");
}

int main(int argc, char** argv) {
    S = argc > 1 ? std::atoi(argv[1]) : 8;
    rec(S, 6, S);
    show("best", best, bestF);
    show("minpos", minpos, minF);
    std::printf("zeros %d\n", zeros);
}
