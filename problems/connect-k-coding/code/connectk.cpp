// 上半平面“从底部插入”连 k 子。两种用法：
//   connectk k x1 x2 x3 ...   按给定的列依次下（黑先），输出赢家和步数
//   connectk k random width games   两个随机玩家对下，输出平均步数和黑胜率
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>
#include <random>

struct Game {
    int k; char turn = 'B';
    std::map<long, std::vector<char>> cols;                // 列 → 从下到上的棋子
    char at(long x, long y) {
        auto it = cols.find(x);
        if (it == cols.end() || y < 0 || y >= (long)it->second.size()) return 0;
        return it->second[y];
    }
    char play(long x) {                                    // 返回 0（继续）、'B'、'W'
        auto& col = cols[x];
        col.insert(col.begin(), turn);                     // 插到最底部，其余上移
        std::set<char> found;
        size_t run = 1;                                    // 竖线：最底下一段
        while (run < col.size() && col[run] == col[0]) ++run;
        if ((int)run >= k) found.insert(col[0]);
        for (long y = 0; y < (long)col.size(); ++y) {      // 横线：这一列每一行
            char c = col[y]; int n = 1;
            for (long xl = x - 1; at(xl, y) == c; --xl) ++n;
            for (long xr = x + 1; at(xr, y) == c; ++xr) ++n;
            if (n >= k) found.insert(c);
        }
        char mover = turn;
        turn = turn == 'B' ? 'W' : 'B';
        if (found.empty()) return 0;
        return found.size() == 1 ? *found.begin() : mover; // 同时连成：下这一步的人赢
    }
};

int main(int argc, char** argv) {
    int k = argc > 1 ? std::atoi(argv[1]) : 4;
    if (argc > 2 && std::strcmp(argv[2], "random") == 0) {
        int width = argc > 3 ? std::atoi(argv[3]) : 7, games = argc > 4 ? std::atoi(argv[4]) : 10000;
        std::mt19937_64 rng(1);
        std::uniform_int_distribution<int> pick(0, width - 1);
        long totMoves = 0, black = 0;
        for (int g = 0; g < games; ++g) {
            Game G; G.k = k;
            for (int t = 1;; ++t) { char w = G.play(pick(rng)); if (w) { totMoves += t; black += (w == 'B'); break; } }
        }
        std::printf("random %.3f %.4f\n", double(totMoves) / games, double(black) / games);
        return 0;
    }
    Game G; G.k = k;
    for (int i = 2; i < argc; ++i) {
        char w = G.play(std::atol(argv[i]));
        if (w) { std::printf("%c %d\n", w, i - 1); return 0; }
    }
    std::printf("none %d\n", argc - 2);
}
