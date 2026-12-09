// 第 12 题 判断 4 个点是否构成正方形：C++17 版，三种输入各一个函数，对应三个 Python 文件。
// 编译：g++ -std=c++17 -O2 -Wall -Wextra square.cpp -o square && ./square
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
using namespace std;

// ① 已知全是整数（对应 square_int.py）：精确比较。坐标绝对值不超过约 1e9 时，距离平方不会超出 long long。
bool is_square_int(const array<pair<long long, long long>, 4>& p) {
    vector<long long> d;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) {
            long long dx = p[i].first - p[j].first, dy = p[i].second - p[j].second;
            d.push_back(dx * dx + dy * dy);
        }
    sort(d.begin(), d.end());
    return d[0] > 0 && d[0] == d[1] && d[1] == d[2] && d[2] == d[3] && d[4] == d[5] && d[4] == 2 * d[0];
}

// ② 实数坐标（对应 square_float.py）：相对容差
bool is_square_float(const array<pair<double, double>, 4>& p, double tol = 1e-9) {
    auto close = [&](double a, double b) { return fabs(a - b) <= tol * max(fabs(a), fabs(b)); };
    vector<double> d;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) {
            double dx = p[i].first - p[j].first, dy = p[i].second - p[j].second;
            d.push_back(dx * dx + dy * dy);
        }
    sort(d.begin(), d.end());
    double s = d[0];
    if (!(s > 0)) return false;
    for (int k = 0; k < 4; ++k)
        if (!close(d[k], s)) return false;
    return close(d[4], 2 * s) && close(d[5], 2 * s);
}

// ③ 整数或有限位小数，以字符串给出（对应 square_fraction.py）：
//    全部放大 10^D 倍变成整数（D 是最多的小数位数），再精确比较。放大不改变"4 个 s、2 个 2s"的模式。
using i128 = __int128;

pair<i128, int> parse_decimal(const string& s) {          // "-0.864198" -> (-864198, 6)
    i128 v = 0;
    int decimals = 0;
    bool neg = false, after_dot = false;
    for (char ch : s) {
        if (ch == '-') neg = true;
        else if (ch == '.') after_dot = true;
        else if (ch >= '0' && ch <= '9') {
            v = v * 10 + (ch - '0');
            if (after_dot) ++decimals;
        }
    }
    return {neg ? -v : v, decimals};
}

bool is_square_decimal(const array<pair<string, string>, 4>& pts) {
    array<pair<i128, int>, 8> raw;
    int D = 0;
    for (int k = 0; k < 4; ++k) {
        raw[2 * k] = parse_decimal(pts[k].first);
        raw[2 * k + 1] = parse_decimal(pts[k].second);
        D = max({D, raw[2 * k].second, raw[2 * k + 1].second});
    }
    array<i128, 8> v;                                         // 统一放大到 D 位小数
    for (int k = 0; k < 8; ++k) {
        v[k] = raw[k].first;
        for (int t = raw[k].second; t < D; ++t) v[k] *= 10;
    }
    vector<i128> d;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) {
            i128 dx = v[2 * i] - v[2 * j], dy = v[2 * i + 1] - v[2 * j + 1];
            d.push_back(dx * dx + dy * dy);
        }
    sort(d.begin(), d.end());
    return d[0] > 0 && d[0] == d[1] && d[1] == d[2] && d[2] == d[3] && d[4] == d[5] && d[4] == 2 * d[0];
}

int main() {
    cout << boolalpha;
    cout << is_square_int({{{0, 0}, {1, 1}, {1, 0}, {0, 1}}}) << " expected true\n";
    cout << is_square_int({{{0, 0}, {2, 1}, {1, 3}, {-1, 2}}}) << " expected true  (rotated)\n";
    cout << is_square_int({{{0, 0}, {2, 1}, {3, 3}, {1, 2}}}) << " expected false (rhombus)\n";
    cout << is_square_int({{{0, 0}, {2, 0}, {2, 1}, {0, 1}}}) << " expected false (rectangle)\n";
    cout << is_square_int({{{1, 1}, {1, 1}, {1, 1}, {1, 1}}}) << " expected false (same point)\n";
    double h = sqrt(3.0) / 2;
    cout << is_square_float({{{0, h + 1}, {-0.5, 0}, {0.5, 0}, {0, h}}}) << " expected false (dart)\n";
    cout << is_square_float({{{0.0, 0.0}, {0.3, 0.1}, {0.2, 0.4}, {-0.1, 0.3}}}) << " expected true  (float, tolerance)\n";
    cout << is_square_decimal({{{"0.123456", "0.654321"}, {"0.123579", "1.641975"},
                                {"-0.864075", "1.642098"}, {"-0.864198", "0.654444"}}}) << " expected true  (6 decimals)\n";
    cout << is_square_decimal({{{"0.123456", "0.654321"}, {"0.123579", "1.641975"},
                                {"-0.864075", "1.642098"}, {"-0.864198", "0.654445"}}}) << " expected false (one digit off)\n";
    return 0;
}
