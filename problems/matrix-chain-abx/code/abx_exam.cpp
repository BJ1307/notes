#include <iostream>
#include <vector>
using namespace std;

vector<double> amv(const vector<double>& A, const vector<double>& B,
                   const vector<double>& x, int n) {
    vector<double> t(n, 0.0), y(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) t[i] += B[i * n + j] * x[j];
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) y[i] += A[i * n + j] * t[j];
    return y;
}

int main() {
    int n;
    cin >> n;
    vector<double> A(n * n), B(n * n), x(n);
    for (auto& v : A) cin >> v;
    for (auto& v : B) cin >> v;
    for (auto& v : x) cin >> v;
    cout.precision(10);
    for (double v : amv(A, B, x, n)) cout << v << " ";
    cout << "\n";
    return 0;
}
