// 第 13 题 交换一对数字后恢复 a² = b：C++17 版，和 swap.py（金标准）一一对应。
// 平方可能超出 long long（约 9.2e18），所以用 __int128（GCC/Clang 扩展，上限约 1.7e38，a 不超过 19 位即可）。
// 编译：g++ -std=c++17 -O2 -Wall -Wextra swap.cpp -o swap && ./swap
#include <algorithm>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
using namespace std;
using i128 = __int128;

string to_str(i128 v) {                 // 标准库不会打印 __int128，手写：不断取个位，最后反转
    if (v == 0) return "0";
    string s;
    while (v > 0) {
        s += char('0' + int(v % 10));
        v /= 10;
    }
    reverse(s.begin(), s.end());
    return s;
}

bool one_swap_apart(const string& s, const string& t) {
    if (s.size() != t.size()) return false;
    vector<int> diff;
    for (int i = 0; i < (int)s.size(); ++i)
        if (s[i] != t[i]) diff.push_back(i);
    return diff.size() == 2 && s[diff[0]] == t[diff[1]] && s[diff[1]] == t[diff[0]];
}

// 返回 {a, b}（十进制字符串）；无解时返回 {"-1", ""}
pair<string, string> recover(const string& x, const string& y) {
    int n = x.size();
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            if (x[i] == x[j]) continue;
            string d = x;
            swap(d[i], d[j]);
            if (d[0] == '0') continue;
            i128 a = 0;
            for (char ch : d) a = a * 10 + (ch - '0');
            string b = to_str(a * a);
            if (one_swap_apart(b, y)) return {d, b};
        }
    return {"-1", ""};
}

int main() {
    vector<pair<string, string>> tests = {
        {"12345", "9250771041"}, {"14325", "9250771041"}, {"52341", "9250771041"},
        {"9876543201", "79546105778997104100"}};
    for (auto& [x, y] : tests) {
        auto [a, b] = recover(x, y);
        cout << x << "^2 = " << y << "  ->  " << a << (b.empty() ? "" : " " + b) << "\n";
    }
    cout << "expected -1; 54321 2950771041; 54321 2950771041; 9876543210 97546105778997104100\n";
    return 0;
}
