// 考场版：交换一对数字后恢复 a² = b。O(L²·L) 次字符操作（L 是 x 的位数）。
// a 最多 19 位时 a² 超过 64 位，用 unsigned __int128 存平方再转成字符串。
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <string>
#include <utility>
using namespace std;

string to_str(unsigned __int128 v) {
    if (v == 0) return "0";
    string s;
    while (v) { s += char('0' + int(v % 10)); v /= 10; }
    reverse(s.begin(), s.end());
    return s;
}
bool oneSwapApart(const string& s, const string& t) {
    if (s.size() != t.size()) return false;
    int p = -1, q = -1, n = 0;
    for (size_t i = 0; i < s.size(); ++i)
        if (s[i] != t[i]) { if (++n > 2) return false; (p < 0 ? p : q) = i; }
    return n == 2 && s[p] == t[q] && s[q] == t[p];
}
pair<string, string> recover(const string& x, const string& y) {   // 无解返回 {"-1", ""}
    for (size_t i = 0; i < x.size(); ++i)
        for (size_t j = i + 1; j < x.size(); ++j) {
            if (x[i] == x[j]) continue;                               // 相同数字换了等于没换
            string a = x; swap(a[i], a[j]);
            if (a[0] == '0') continue;                                // 不能有前导零
            unsigned __int128 v = 0;
            for (char c : a) v = v * 10 + (c - '0');
            string b = to_str(v * v);
            if (oneSwapApart(b, y)) return {a, b};
        }
    return {"-1", ""};
}

int main() {                                                          // 测试用：每行 x y
    string x, y;
    while (cin >> x >> y) { auto [a, b] = recover(x, y); printf("%s %s\n", a.c_str(), b.c_str()); }
}
