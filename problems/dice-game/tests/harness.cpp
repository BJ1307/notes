// 测试用：读入若干组骰子，输出 dice.cpp 里每个方法的结果。
#define main demo_main
#include "../code/dice.cpp"
#undef main
#include <cstdio>

int main() {
    int T;
    cin >> T;
    DiceGame game;
    while (T--) {
        int k;
        cin >> k;
        vector<vector<int>> dice(k);
        for (auto& d : dice) {
            int f;
            cin >> f;
            d.resize(f);
            for (auto& v : d) cin >> v;
        }
        auto [i, j, p] = game.alice_best_choice(dice);
        printf("%.17g %d %d %.17g %d %d %.17g %s\n", game.win_probability(dice[0], dice[1]), i, j, p,
               game.alice_advantage_choice(dice), (int)game.alice_has_advantage(dice),
               game.alice_win_probability(dice), game.winner(dice).c_str());
    }
    return 0;
}
