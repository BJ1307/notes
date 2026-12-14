#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
using namespace std;
using Mat = vector<vector<double>>;

vector<double> lstsq(Mat A, const vector<double>& b) {
    size_t m = A.size(), k = A[0].size();
    for (size_t r = 0; r < m; ++r) A[r].push_back(b[r]);
    Mat R(k + 1, vector<double>(k + 1, 0.0));
    for (size_t j = 0; j <= k; ++j) {
        for (size_t i = 0; i < j && i < k; ++i) {
            double dot = 0;
            for (size_t r = 0; r < m; ++r) dot += A[r][i] * A[r][j];
            R[i][j] = dot;
            for (size_t r = 0; r < m; ++r) A[r][j] -= dot * A[r][i];
        }
        if (j == k) break;
        double nrm = 0;
        for (size_t r = 0; r < m; ++r) nrm += A[r][j] * A[r][j];
        R[j][j] = sqrt(nrm);
        for (size_t r = 0; r < m; ++r) A[r][j] /= R[j][j];
    }
    vector<double> x(k);
    for (size_t j = k; j-- > 0;) {
        double s = R[j][k];
        for (size_t c = j + 1; c < k; ++c) s -= R[j][c] * x[c];
        x[j] = s / R[j][j];
    }
    return x;
}

int main() {
    size_t n, p;
    double lam;
    cin >> n >> p >> lam;
    Mat X(n, vector<double>(p));
    vector<double> y(n), xm(p, 0.0);
    double ym = 0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < p; ++j) { cin >> X[i][j]; xm[j] += X[i][j] / n; }
        cin >> y[i];
        ym += y[i] / n;
    }
    Mat A(n + p, vector<double>(p, 0.0));
    vector<double> b(n + p, 0.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < p; ++j) A[i][j] = X[i][j] - xm[j];
        b[i] = y[i] - ym;
    }
    for (size_t j = 0; j < p; ++j) A[n + j][j] = sqrt(lam);
    vector<double> beta = lstsq(A, b);
    double b0 = ym;
    for (size_t j = 0; j < p; ++j) b0 -= xm[j] * beta[j];
    printf("%.6f", b0);
    for (size_t j = 0; j < p; ++j) printf(" %.6f", beta[j]);
    printf("\n");
    return 0;
}
