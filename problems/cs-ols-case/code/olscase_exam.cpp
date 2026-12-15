// 数据题的 C++ 考场版：读 CSV、做哑变量、加截距和平方项、闭式最小二乘、标准误和 t 值、R 方，
// 以及第 7 问的岭回归和 Lasso。
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra -o olscase olscase_exam.cpp && ./olscase data.csv
// CSV 的列：x1,x2,x3,x4,x5,y（第一行是表头）
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;                        // 按行存

Vec solve(Mat A, Vec b) {                            // 高斯消元，按列选主元
    const std::size_t p = b.size();
    for (std::size_t k = 0; k < p; ++k) {
        std::size_t piv = k;
        for (std::size_t i = k + 1; i < p; ++i)
            if (std::fabs(A[i][k]) > std::fabs(A[piv][k])) piv = i;
        std::swap(A[k], A[piv]);
        std::swap(b[k], b[piv]);
        for (std::size_t i = k + 1; i < p; ++i) {
            const double f = A[i][k] / A[k][k];
            for (std::size_t j = k; j < p; ++j) A[i][j] -= f * A[k][j];
            b[i] -= f * b[k];
        }
    }
    Vec x(p);
    for (std::size_t k = p; k-- > 0;) {
        double s = b[k];
        for (std::size_t j = k + 1; j < p; ++j) s -= A[k][j] * x[j];
        x[k] = s / A[k][k];
    }
    return x;
}

Vec ridge(Mat XtX, const Vec& Xty, double lam) {     // 第 7 问：截距（第 0 列）不惩罚
    for (std::size_t a = 1; a < XtX.size(); ++a) XtX[a][a] += lam;
    return solve(XtX, Xty);
}

Vec lasso(const Mat& X, const Vec& y, double lam, int sweeps = 200) {   // 第 7 问：坐标下降
    const std::size_t n = X.size(), k = X[0].size();
    Vec beta(k, 0.0), r = y, c(k, 0.0);
    for (const Vec& row : X)
        for (std::size_t j = 0; j < k; ++j) c[j] += row[j] * row[j] / n;
    for (int s = 0; s < sweeps; ++s)
        for (std::size_t j = 0; j < k; ++j) {
            double z = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                r[i] += X[i][j] * beta[j];                 // 先把第 j 列的贡献加回残差
                z += X[i][j] * r[i] / n;
            }
            beta[j] = (j == 0 ? z : (z > lam ? z - lam : (z < -lam ? z + lam : 0.0))) / c[j];
            for (std::size_t i = 0; i < n; ++i) r[i] -= X[i][j] * beta[j];
        }
    return beta;
}

int main(int argc, char** argv) {
    std::ifstream in(argc > 1 ? argv[1] : "data.csv");
    std::string line, cell;
    std::getline(in, line);                          // 跳过表头
    const std::vector<std::string> L4 = {"B", "C", "D"}, L5 = {"mid", "high"};   // 基准类 A、low 不要
    Mat X;
    Vec y;
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::vector<std::string> f;
        while (std::getline(ss, cell, ',')) f.push_back(cell);
        const double x1 = std::stod(f[0]);
        Vec row = {1.0, x1, std::stod(f[1]), std::stod(f[2])};   // 截距和三个连续变量
        for (const std::string& c : L4) row.push_back(f[3] == c ? 1.0 : 0.0);
        for (const std::string& c : L5) row.push_back(f[4] == c ? 1.0 : 0.0);
        row.push_back(x1 * x1);                      // 第 2 问加的平方项
        X.push_back(row);
        y.push_back(std::stod(f[5]));
    }
    const std::size_t n = X.size(), k = X[0].size();
    Mat XtX(k, Vec(k, 0.0));
    Vec Xty(k, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t a = 0; a < k; ++a) {
            Xty[a] += X[i][a] * y[i];
            for (std::size_t b = 0; b < k; ++b) XtX[a][b] += X[i][a] * X[i][b];
        }
    const Vec beta = solve(XtX, Xty);
    double ssr = 0.0, sst = 0.0, ybar = 0.0;
    for (double v : y) ybar += v / n;
    for (std::size_t i = 0; i < n; ++i) {
        double pred = 0.0;
        for (std::size_t a = 0; a < k; ++a) pred += X[i][a] * beta[a];
        ssr += (y[i] - pred) * (y[i] - pred);
        sst += (y[i] - ybar) * (y[i] - ybar);
    }
    const double s2 = ssr / static_cast<double>(n - k);   // 噪声方差：除以 n 减列数
    const char* names[] = {"const", "x1", "x2", "x3", "x4_B", "x4_C", "x4_D", "x5_mid", "x5_high", "x1^2"};
    for (std::size_t a = 0; a < k; ++a) {
        Vec e(k, 0.0);
        e[a] = 1.0;
        const double se = std::sqrt(s2 * solve(XtX, e)[a]);   // (X转置X) 之逆的第 a 个对角元
        std::printf("%-8s %12.8f %12.8f %10.4f\n", names[a], beta[a], se, beta[a] / se);
    }
    std::printf("R2 %.8f\n", 1.0 - ssr / sst);
    std::printf("ridge");
    for (double v : ridge(XtX, Xty, 100.0)) std::printf(" %.8f", v);
    std::printf("\nlasso");
    for (double v : lasso(X, y, 0.05)) std::printf(" %.8f", v);
    std::printf("\n");
}
