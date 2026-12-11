// 考场版：Lasso 坐标下降。Z 按列存且已标准化（每列 (1/n)Σz² = 1），y 已中心化；目标 (1/2n)‖y − Zb‖² + λ‖b‖₁。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
using namespace std;

vector<double> lassoCD(const vector<vector<double>>& Z, const vector<double>& y, double lam,
                       int maxSweeps = 100000, double tol = 1e-12) {
    const size_t p = Z.size(), n = y.size();
    vector<double> b(p, 0.0), r = y;                            // b = 0 时残差就是 y
    for (int sweep = 0; sweep < maxSweeps; ++sweep) {
        double biggest = 0;
        for (size_t j = 0; j < p; ++j) {
            double rho = 0;
            for (size_t i = 0; i < n; ++i) rho += Z[j][i] * r[i];
            rho = rho / n + b[j];                               // 把第 j 个的贡献加回来
            const double nb = fabs(rho) > lam ? copysign(fabs(rho) - lam, rho) : 0.0;   // 软阈值
            if (nb != b[j]) {
                for (size_t i = 0; i < n; ++i) r[i] -= Z[j][i] * (nb - b[j]);           // 增量更新残差
                biggest = max(biggest, fabs(nb - b[j]));
                b[j] = nb;
            }
        }
        if (biggest < tol) break;                               // 一整轮几乎没动：收敛
    }
    return b;
}

int main() {                                                    // 测试用：n p lam，n 行 p 个 z 和 1 个 y
    size_t n, p; double lam; cin >> n >> p >> lam;
    vector<vector<double>> Z(p, vector<double>(n));
    vector<double> y(n);
    for (size_t i = 0; i < n; ++i) { for (size_t j = 0; j < p; ++j) cin >> Z[j][i]; cin >> y[i]; }
    for (double v : lassoCD(Z, y, lam)) printf("%.12g ", v);
    printf("\n");
}
