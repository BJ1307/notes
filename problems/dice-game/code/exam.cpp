// 考场版：骰子游戏四问。排序 + lower_bound 数赢面；和 1/2 的比较用整数。
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
using namespace std;
using Die = vector<int>;

long long wins(const Die& a, const Die& sb) {          // sb 已排序；a 的面严格大于 sb 的面的对数
    long long w = 0;
    for (int x : a) w += lower_bound(sb.begin(), sb.end(), x) - sb.begin();
    return w;
}
double winProbability(const Die& a, Die b) {           // 第一问
    sort(b.begin(), b.end());
    return double(wins(a, b)) / (double(a.size()) * b.size());
}
int sgn(const vector<Die>& s, int i, int j) {          // P(i 赢 j) 和 1/2 比
    long long d = 2 * wins(s[i], s[j]) - (long long)s[i].size() * s[j].size();
    return (d > 0) - (d < 0);
}
vector<Die> sorted_all(vector<Die> d) { for (auto& x : d) sort(x.begin(), x.end()); return d; }

bool aliceHasAdvantage(const vector<Die>& dice) {      // 第二问：O(k) 次比较
    auto s = sorted_all(dice);
    int k = s.size(), c = 0;
    for (int j = 1; j < k; ++j) if (sgn(s, c, j) <= 0) c = j;
    for (int j = 0; j < k; ++j) if (j != c && sgn(s, c, j) <= 0) return false;
    return true;
}
double aliceWinProbability(const vector<Die>& dice) {  // 第三问：max over i of min over j
    auto s = sorted_all(dice);
    int k = s.size();
    double best = -1;
    for (int i = 0; i < k; ++i) {
        double worst = 2;
        for (int j = 0; j < k; ++j)
            if (j != i) worst = min(worst, double(wins(s[i], s[j])) / (double(s[i].size()) * s[j].size()));
        best = max(best, worst);
    }
    return best;
}
string winner(const vector<Die>& dice) {               // 第四问
    auto s = sorted_all(dice);
    int k = s.size(), best = -1;
    for (int i = 0; i < k && best < 1; ++i) {
        int worst = 1;
        for (int j = 0; j < k && worst > best; ++j) if (j != i) worst = min(worst, sgn(s, i, j));
        best = max(best, worst);
    }
    return best > 0 ? "Alice" : best == 0 ? "Tie" : "Bob";
}

int main() {                                           // 测试用：k，然后每颗骰子“面数 各面”
    int k; cin >> k;
    vector<Die> d(k);
    for (auto& x : d) { int n; cin >> n; x.resize(n); for (auto& v : x) cin >> v; }
    printf("%.10f %d %.10f %s\n", winProbability(d[0], d[1]), (int)aliceHasAdvantage(d), aliceWinProbability(d), winner(d).c_str());
}
