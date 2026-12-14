#include <iostream>
#include <vector>
using namespace std;

double sumPairwiseSq(const vector<double>& X, int N, int d) {
    if (N == 0) return 0.0;
    vector<double> mu(d, 0.0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < d; ++j) mu[j] += X[i * d + j];
    for (double& m : mu) m /= N;
    double s = 0.0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < d; ++j) {
            double c = X[i * d + j] - mu[j];
            s += c * c;
        }
    return 2.0 * N * s;
}

int main() {
    int N, d;
    cin >> N >> d;
    vector<double> X(static_cast<size_t>(N) * d);
    for (auto& v : X) cin >> v;
    cout.precision(15);
    cout << sumPairwiseSq(X, N, d) << "\n";
    return 0;
}
