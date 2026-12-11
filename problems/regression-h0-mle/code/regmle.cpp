// 第 91 题：正态线性模型的最大似然闭式解、标准误、t、R²、F、似然比（C++17，只用标准库）。
// 用法（stdin）："n p sigma seed b0 b1 … b_{p−1}"，数据由和 Python 完全相同的随机数生成。
// 输出：beta、σ²(MLE)、s²、标准误、t、R² 的三种算法、F、LR、最大对数似然。
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;

class Normals {
    uint64_t s_;
    uint64_t raw() {
        s_ += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
public:
    explicit Normals(uint64_t seed) : s_(seed) {}
    double next() {
        const double u1 = (static_cast<double>(raw() >> 11) + 1.0) * std::ldexp(1.0, -53);
        const double u2 = static_cast<double>(raw() >> 11) * std::ldexp(1.0, -53);
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
    }
};

// Cholesky：A = LLᵀ（A 对称正定）
Mat cholesky(const Mat& A) {
    const size_t p = A.size();
    Mat L(p, Vec(p, 0.0));
    for (size_t j = 0; j < p; ++j) {
        double s = A[j][j];
        for (size_t k = 0; k < j; ++k) s -= L[j][k] * L[j][k];
        L[j][j] = std::sqrt(s);
        for (size_t i = j + 1; i < p; ++i) {
            double t = A[i][j];
            for (size_t k = 0; k < j; ++k) t -= L[i][k] * L[j][k];
            L[i][j] = t / L[j][j];
        }
    }
    return L;
}

// 解 LLᵀx = b：先前代 Lz = b，再回代 Lᵀx = z
Vec chol_solve(const Mat& L, Vec b) {
    const size_t p = L.size();
    for (size_t i = 0; i < p; ++i) {
        for (size_t k = 0; k < i; ++k) b[i] -= L[i][k] * b[k];
        b[i] /= L[i][i];
    }
    for (size_t i = p; i-- > 0;) {
        for (size_t k = i + 1; k < p; ++k) b[i] -= L[k][i] * b[k];
        b[i] /= L[i][i];
    }
    return b;
}

int main() {
    size_t n, p;
    double sigma;
    uint64_t seed;
    while (std::cin >> n >> p >> sigma >> seed) {
        Vec beta(p);
        for (auto& b : beta) std::cin >> b;
        Normals g(seed);
        std::vector<double> z(n * p);
        for (auto& v : z) v = g.next();
        Mat X(n, Vec(p, 1.0));
        Vec y(n);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 1; j < p; ++j) X[i][j] = z[i * (p - 1) + (j - 1)];   // 和 numpy 的 reshape 同序
            double mu = 0;
            for (size_t j = 0; j < p; ++j) mu += X[i][j] * beta[j];
            y[i] = mu + sigma * z[n * (p - 1) + i];
        }
        // 正规方程 XᵀX b = Xᵀy
        Mat A(p, Vec(p, 0.0));
        Vec c(p, 0.0);
        for (size_t i = 0; i < n; ++i)
            for (size_t a = 0; a < p; ++a) {
                c[a] += X[i][a] * y[i];
                for (size_t b = 0; b < p; ++b) A[a][b] += X[i][a] * X[i][b];
            }
        const Mat L = cholesky(A);
        const Vec b = chol_solve(L, c);
        double ybar = 0;
        for (double v : y) ybar += v;
        ybar /= n;
        double sse = 0, sst = 0, ssr = 0, syy = 0, syh = 0, shh = 0, hbar = 0;
        Vec yhat(n);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < p; ++j) yhat[i] += X[i][j] * b[j];
            hbar += yhat[i];
        }
        hbar /= n;
        for (size_t i = 0; i < n; ++i) {
            const double r = y[i] - yhat[i];
            sse += r * r;
            sst += (y[i] - ybar) * (y[i] - ybar);
            ssr += (yhat[i] - ybar) * (yhat[i] - ybar);
            syy += (y[i] - ybar) * (y[i] - ybar);
            shh += (yhat[i] - hbar) * (yhat[i] - hbar);
            syh += (y[i] - ybar) * (yhat[i] - hbar);
        }
        const double s2_mle = sse / n, s2 = sse / (n - p);
        const double ll1 = -0.5 * n * (std::log(2 * M_PI * s2_mle) + 1.0);
        const double ll0 = -0.5 * n * (std::log(2 * M_PI * sst / n) + 1.0);
        const double r2 = 1 - sse / sst;
        std::printf("beta");
        for (double v : b) std::printf(" %.12f", v);
        std::printf("\ns2_mle %.12f s2 %.12f\nse", s2_mle, s2);
        for (size_t j = 0; j < p; ++j) {
            Vec e(p, 0.0);
            e[j] = 1.0;
            const Vec col = chol_solve(L, e);          // (XᵀX)⁻¹ 的第 j 列
            std::printf(" %.12f", std::sqrt(s2 * col[j]));
        }
        std::printf("\nR2 %.12f R2_ssr %.12f R2_corr %.12f\n", r2, ssr / sst, syh * syh / (syy * shh));
        std::printf("F %.10f LR %.10f ll1 %.10f ll0 %.10f\n", (r2 / (p - 1)) / ((1 - r2) / (n - p)),
                    2 * (ll1 - ll0), ll1, ll0);
    }
    return 0;
}
