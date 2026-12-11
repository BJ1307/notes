// 考场版：A^k x。二进制拆分：O(n³ log k)；k 比 n·log k 小时，直接乘 k 次向量 O(k n²) 更快。矩阵按行存成一维。
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
using Vec = vector<double>;

Vec matvec(const Vec& A, const Vec& x, int n) {           // n²
    Vec y(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) y[i] += A[i * n + j] * x[j];
    return y;
}
Vec matmul(const Vec& A, const Vec& B, int n) {           // n³，i-k-j 顺序对缓存友好
    Vec C(n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const double a = A[i * n + k];
            for (int j = 0; j < n; ++j) C[i * n + j] += a * B[k * n + j];
        }
    return C;
}
Vec powerVec(Vec P, Vec y, int n, long long k) {
    if (k < 0) throw invalid_argument("k < 0");
    long long logk = 0;
    for (long long t = k; t > 1; t >>= 1) ++logk;
    if (k <= n * (logk + 1)) {                             // k 小：直接 k 次 A·y
        while (k--) y = matvec(P, y, n);
        return y;
    }
    while (k > 0) {                                        // 二进制拆分
        if (k & 1) y = matvec(P, y, n);
        k >>= 1;
        if (k > 0) P = matmul(P, P, n);
    }
    return y;                                              // k = 0 时就是 x
}

int main() {                                               // 测试用：n k，n×n 个数，n 个数
    int n; long long k; cin >> n >> k;
    Vec A(n * n), x(n);
    for (auto& v : A) cin >> v;
    for (auto& v : x) cin >> v;
    for (double v : powerVec(A, x, n, k)) printf("%.12g ", v);
    printf("\n");
}
