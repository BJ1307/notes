// 第 37 题：加入一个自变量前后，旧拟合值和拟合值变化的相关系数
// 用"投影"的办法从头算：对 [1, x_1, ..., x_k] 做修正的 Gram–Schmidt 正交化，得到一组两两垂直的单位向量 Q，
// 旧拟合值 = y 在 Q 张成的空间上的投影；新自变量 z 去掉它在这个空间里的部分得到 z̃；
// 拟合值的变化 = y 在 z̃ 上的投影。同时把 z 加进去重新正交化、直接算新拟合值，两种算法互相核对。
// 输入：n k，然后 n 行 "x_1 ... x_k z y"。输出：两种算法的差、相关系数（或 undefined）、几个长度。

#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

using Vec = std::vector<double>;

double dot(const Vec& a, const Vec& b) {
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

// 修正的 Gram–Schmidt：把 cols 一列一列正交化；和前面几乎线性相关的列（剩下的长度很小）直接丢掉
std::vector<Vec> orthonormal_basis(const std::vector<Vec>& cols) {
    std::vector<Vec> Q;
    for (Vec v : cols) {
        const double orig = std::sqrt(dot(v, v));
        for (const Vec& q : Q) {                          // 依次减掉在每个 q 上的分量
            const double c = dot(q, v);
            for (std::size_t i = 0; i < v.size(); ++i) v[i] -= c * q[i];
        }
        const double len = std::sqrt(dot(v, v));
        if (len <= 1e-10 * std::max(1.0, orig)) continue;   // 是前面各列的线性组合：没有新方向
        for (double& x : v) x /= len;
        Q.push_back(v);
    }
    return Q;
}

Vec project(const std::vector<Vec>& Q, const Vec& y) {   // y 在 Q 张成的空间上的投影 = Σ (qᵀy) q
    Vec p(y.size(), 0.0);
    for (const Vec& q : Q) {
        const double c = dot(q, y);
        for (std::size_t i = 0; i < y.size(); ++i) p[i] += c * q[i];
    }
    return p;
}

double centered_norm(const Vec& a) {
    double m = 0;
    for (double x : a) m += x;
    m /= a.size();
    double s = 0;
    for (double x : a) s += (x - m) * (x - m);
    return std::sqrt(s);
}

int main() {
    int n, k;
    std::cin >> n >> k;
    std::vector<Vec> cols(k + 1, Vec(n));                 // 第 0 列是截距（全 1）
    Vec z(n), y(n);
    for (int i = 0; i < n; ++i) {
        cols[0][i] = 1.0;
        for (int j = 1; j <= k; ++j) std::cin >> cols[j][i];
        std::cin >> z[i] >> y[i];
    }
    const std::vector<Vec> Q_old = orthonormal_basis(cols);
    const Vec y_old = project(Q_old, y);

    Vec z_t = z;                                          // z̃ = z − (z 在旧空间里的投影)
    const Vec pz = project(Q_old, z);
    for (int i = 0; i < n; ++i) z_t[i] -= pz[i];
    const double zz = dot(z_t, z_t);
    Vec delta(n, 0.0);
    if (zz > 1e-20 * std::max(1.0, dot(z, z))) {          // z 不是旧自变量的线性组合
        const double gamma = dot(z_t, y) / zz;            // 也就是新回归里 z 的系数（FWL 定理）
        for (int i = 0; i < n; ++i) delta[i] = gamma * z_t[i];
    }

    std::vector<Vec> cols_new = cols;                     // 直接做新回归，用来核对
    cols_new.push_back(z);
    const Vec y_new = project(orthonormal_basis(cols_new), y);
    double maxdiff = 0;
    for (int i = 0; i < n; ++i) maxdiff = std::max(maxdiff, std::fabs((y_new[i] - y_old[i]) - delta[i]));

    double sum_d = 0;
    for (double d : delta) sum_d += d;
    const double a = centered_norm(y_old), b = centered_norm(delta);
    std::printf("check_max_diff=%.1e sum_delta=%.1e inner(y_old,delta)=%.1e\n", maxdiff, sum_d, dot(y_old, delta));
    if (a < 1e-10 || b < 1e-10) {
        std::printf("corr=undefined (sd_y_old=%.3e sd_delta=%.3e)\n", a, b);
    } else {
        double m1 = 0, m2 = 0;
        for (int i = 0; i < n; ++i) { m1 += y_old[i]; m2 += delta[i]; }
        m1 /= n; m2 /= n;
        double c = 0;
        for (int i = 0; i < n; ++i) c += (y_old[i] - m1) * (delta[i] - m2);
        std::printf("corr=%.3e\n", c / (a * b));
    }
    return 0;
}
