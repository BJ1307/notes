#include <iostream>
#include <map>
#include <set>
#include <vector>

int k;                                              // 连几个算赢
std::map<long, std::vector<char>> cols;             // 列号 → 从下到上的棋子

char at(long x, long y) {                           // (x, y) 上的棋子，没有就返回 0
    auto it = cols.find(x);
    if (it == cols.end() || y >= (long)it->second.size()) return 0;
    return it->second[y];
}

std::set<char> lines_through(long x) {              // 第 x 列上有 k 连的颜色
    std::vector<char>& col = cols[x];
    std::set<char> found;
    long run = 1;                                   // 竖线：最底下一段
    while (run < (long)col.size() && col[run] == col[0]) ++run;
    if (run >= k) found.insert(col[0]);
    for (long y = 0; y < (long)col.size(); ++y) {   // 横线：这一列每一行
        char c = col[y];
        long n = 1;
        for (long l = x - 1; at(l, y) == c; --l) ++n;
        for (long r = x + 1; at(r, y) == c; ++r) ++n;
        if (n >= k) found.insert(c);
    }
    return found;
}

int main() {
    std::cin >> k;
    char turn = 'B';
    long x, step = 0;
    while (std::cin >> x) {
        ++step;
        std::vector<char>& col = cols[x];
        col.insert(col.begin(), turn);              // 插到最底部，其余上移
        std::set<char> found = lines_through(x);
        if (!found.empty()) {                       // 同时连成：下这一步的人赢
            std::cout << (found.size() == 1 ? *found.begin() : turn) << " " << step << "\n";
            return 0;
        }
        turn = turn == 'B' ? 'W' : 'B';
    }
    std::cout << "none " << step << "\n";
}
