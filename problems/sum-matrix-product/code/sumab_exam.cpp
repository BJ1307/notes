#include <iostream>
#include <vector>
using namespace std;

double sumAB(const vector<double>& A, const vector<double>& B, int n) {
    vector<double> col(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) col[k] += A[i * n + k];
    double s = 0.0;
    for (int k = 0; k < n; ++k) {
        double row = 0.0;
        for (int j = 0; j < n; ++j) row += B[k * n + j];
        s += col[k] * row;
    }
    return s;
}

int main() {
    int n;
    cin >> n;
    vector<double> A(n * n), B(n * n);
    for (auto& v : A) cin >> v;
    for (auto& v : B) cin >> v;
    cout.precision(15);
    cout << sumAB(A, B, n) << "\n";
    return 0;
}
