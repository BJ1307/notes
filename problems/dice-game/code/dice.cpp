// 第 11 题 骰子游戏：C++17 版，和 dice.py（金标准）一一对应，方法名也相同。
// 编译：g++ -std=c++17 -O2 -Wall -Wextra dice.cpp -o dice && ./dice
#include <algorithm>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>
using namespace std;

class DiceGame {
    // Alice 用 die_a、Bob 用已排好序的 sorted_b 时，"Alice 严格更大"的面对数
    long long wins(const vector<int>& die_a, const vector<int>& sorted_b) const {
        long long w = 0;
        for (int x : die_a)
            w += lower_bound(sorted_b.begin(), sorted_b.end(), x) - sorted_b.begin();
        return w;
    }

    static vector<vector<int>> sorted_copy(vector<vector<int>> dice) {   // 按值传入，排的是副本
        for (auto& d : dice) sort(d.begin(), d.end());
        return dice;
    }

public:
    // 第一问：P(A > B)
    double win_probability(const vector<int>& die_a, vector<int> die_b) const {
        sort(die_b.begin(), die_b.end());
        return (double)wins(die_a, die_b) / ((long long)die_a.size() * (long long)die_b.size());
    }

    // 第二问：返回那颗对其余每颗胜率都严格超过 1/2 的骰子；没有就返回 -1（Python 里是 None）
    int alice_advantage_choice(const vector<vector<int>>& dice) const {
        auto s = sorted_copy(dice);
        int k = s.size();
        auto beats = [&](int i, int j) {
            return 2 * wins(s[i], s[j]) > (long long)s[i].size() * (long long)s[j].size();
        };
        int c = 0;
        for (int j = 1; j < k; ++j)
            if (!beats(c, j)) c = j;
        for (int j = 0; j < k; ++j)
            if (j != c && !beats(c, j)) return -1;
        return c;
    }

    bool alice_has_advantage(const vector<vector<int>>& dice) const {
        return alice_advantage_choice(dice) != -1;
    }

    // 第三问：(Alice 选哪颗, Bob 怎么应对, Alice 的胜率)
    tuple<int, int, double> alice_best_choice(const vector<vector<int>>& dice) const {
        auto s = sorted_copy(dice);
        int k = s.size();
        int best_i = -1, best_j = -1;
        double best = -1.0;
        for (int i = 0; i < k; ++i) {
            double worst = 2.0;                          // 比任何概率都大
            int reply = -1;
            for (int j = 0; j < k; ++j) {
                if (j == i) continue;
                double p = (double)wins(s[i], s[j]) / ((long long)s[i].size() * (long long)s[j].size());
                if (p < worst) worst = p, reply = j;     // 严格小于：并列时保留下标小的 j
            }
            if (worst > best) best_i = i, best_j = reply, best = worst;
        }
        return {best_i, best_j, best};
    }

    double alice_win_probability(const vector<vector<int>>& dice) const {
        return get<2>(alice_best_choice(dice));
    }

    // 第四问：每一对只看谁占优（+1 / 0 / -1），双方最优时的结局
    string winner(const vector<vector<int>>& dice) const {
        auto s = sorted_copy(dice);
        int k = s.size();
        auto result = [&](int i, int j) {
            long long diff = 2 * wins(s[i], s[j]) - (long long)s[i].size() * (long long)s[j].size();
            return (diff > 0) - (diff < 0);
        };
        int best = -1;
        for (int i = 0; i < k && best < 1; ++i) {
            int worst = 1;
            for (int j = 0; j < k && worst > best; ++j)
                if (j != i) worst = min(worst, result(i, j));
            best = max(best, worst);
        }
        return best == 1 ? "Alice" : best == 0 ? "Tie" : "Bob";
    }
};

int main() {
    DiceGame game;
    cout << game.win_probability({1, 3, 3}, {2, 3}) << " expected 0.333333\n";
    vector<vector<vector<int>>> tests = {
        {{1, 4, 4}, {2}, {3}},
        {{1, 2}, {1}},
        {{2, 4, 9}, {1, 6, 8}, {3, 5, 7}},
    };
    for (auto& dice : tests) {
        auto [i, j, p] = game.alice_best_choice(dice);
        cout << "best choice (" << i << ", " << j << ", " << p << ")"
             << " | advantage choice " << game.alice_advantage_choice(dice)
             << " | winner " << game.winner(dice) << "\n";
    }
    cout << "expected (0, 1, 0.666667) | 0 | Alice; (0, 1, 0.5) | -1 | Tie; (0, 2, 0.444444) | -1 | Bob\n";
    cout << game.winner({{1, 4}, {2, 3}}) << " expected Tie\n";
    return 0;
}
