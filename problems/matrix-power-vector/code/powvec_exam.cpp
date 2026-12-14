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
    for (long long t = k; t > 0; t >>= 1) ++logk;          // k 的二进制位数
    if (k <= n * logk) {                                   // k 小（含 k = 0）：直接 k 次 A·y
        while (k--) y = matvec(P, y, n);
        return y;
    }
    while (k > 0) {                                        // 二进制拆分
        if (k & 1) y = matvec(P, y, n);
        k >>= 1;
        if (k > 0) P = matmul(P, P, n);
    }
    return y;
}

int main() {
    int n;
    long long k;
    cin >> n >> k;
    Vec A(n * n), x(n);
    for (auto& v : A) cin >> v;
    for (auto& v : x) cin >> v;
    cout.precision(12);
    for (double v : powerVec(A, x, n, k)) cout << v << " ";
    cout << "\n";
    return 0;
}
