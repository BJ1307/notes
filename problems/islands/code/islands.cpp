// 第 10 题 岛屿与飞地：C++17 版，和 islands.py（金标准）一一对应。
// 编译：g++ -std=c++17 -O2 -Wall -Wextra islands.cpp -o islands && ./islands
#include <algorithm>
#include <iostream>
#include <queue>
#include <utility>
#include <vector>
using namespace std;

using Grid = vector<vector<int>>;
using Cells = vector<pair<int, int>>;
using Dirs = vector<pair<int, int>>;

// 和 Python 一样：D8 是 3×3 的九个偏移（包括 (0,0) 自己），D4 是上下左右
const Dirs D8 = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 0}, {0, 1}, {1, -1}, {1, 0}, {1, 1}};
const Dirs D4 = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};

// 递归 flood：把和 (i, j) 连通、值为 from 的格子全部改成 to，返回改了多少格。
// cells 不为空指针时，顺便记下改过的坐标。
int flood(Grid& g, int i, int j, int from, int to, const Dirs& dirs, Cells* cells = nullptr) {
    if (i < 0 || i >= (int)g.size() || j < 0 || j >= (int)g[0].size() || g[i][j] != from) return 0;
    g[i][j] = to;
    if (cells) cells->push_back({i, j});
    int size = 1;
    for (auto [di, dj] : dirs) size += flood(g, i + di, j + dj, from, to, dirs, cells);
    return size;
}

// Part 1：最大岛屿的大小（会把陆地改成水，和 Python 一样修改传入的网格）
int largest_island(Grid& grid) {
    int best = 0;
    for (int r = 0; r < (int)grid.size(); ++r)
        for (int c = 0; c < (int)grid[r].size(); ++c)
            best = max(best, flood(grid, r, c, 0, 1, D8));
    return best;
}

// Part 1 变体：最大岛屿的坐标（并列时取扫描顺序里先遇到的那座，坐标排好序）
Cells largest_island_cells(Grid& grid) {
    Cells best;
    for (int r = 0; r < (int)grid.size(); ++r)
        for (int c = 0; c < (int)grid[r].size(); ++c) {
            Cells cells;
            flood(grid, r, c, 0, 1, D8, &cells);
            if (cells.size() > best.size()) best = cells;
        }
    sort(best.begin(), best.end());
    return best;
}

// Python 里每个 Part 2 函数开头都有的三行：四周包一圈水，从角上把外海涂成 2，再把碰到外海的岛沉掉。
// C++ 里抽成两个小函数，逻辑完全相同。
Grid pad(const Grid& grid) {
    int C = grid.empty() ? 0 : (int)grid[0].size();
    Grid g;
    g.push_back(vector<int>(C + 2, 1));
    for (const auto& row : grid) {
        vector<int> r = {1};
        r.insert(r.end(), row.begin(), row.end());
        r.push_back(1);
        g.push_back(r);
    }
    g.push_back(vector<int>(C + 2, 1));
    return g;
}

void sink_coastal(Grid& g) {
    flood(g, 0, 0, 1, 2, D4);                       // 外海：从左上角出发、按 4 方向连通的水
    for (int i = 0; i < (int)g.size(); ++i)
        for (int j = 0; j < (int)g[i].size(); ++j)
            if (g[i][j] == 2)
                for (auto [di, dj] : D4) flood(g, i + di, j + dj, 0, 1, D8);   // 碰到外海的岛整座沉掉
}

// Part 2：是否存在飞地（不修改传入的网格）
bool has_enclave(const Grid& grid) {
    Grid g = pad(grid);
    sink_coastal(g);
    for (const auto& row : g)
        if (find(row.begin(), row.end(), 0) != row.end()) return true;
    return false;
}

// Part 2 变体：每座飞地的坐标（换回原网格的坐标）
vector<Cells> enclave_islands(const Grid& grid) {
    Grid g = pad(grid);
    sink_coastal(g);
    vector<Cells> islands;
    for (int i = 0; i < (int)g.size(); ++i)
        for (int j = 0; j < (int)g[i].size(); ++j)
            if (g[i][j] == 0) {
                Cells cells;
                flood(g, i, j, 0, 1, D8, &cells);
                for (auto& [r, c] : cells) --r, --c;
                sort(cells.begin(), cells.end());
                islands.push_back(cells);
            }
    return islands;
}

// 湖：每个湖（不和外海连通的水，按 4 方向连通）的大小
vector<int> lake_sizes(const Grid& grid) {
    Grid g = pad(grid);
    flood(g, 0, 0, 1, 2, D4);
    vector<int> sizes;
    for (int i = 0; i < (int)g.size(); ++i)
        for (int j = 0; j < (int)g[i].size(); ++j)
            if (g[i][j] == 1) sizes.push_back(flood(g, i, j, 1, 2, D4));
    return sizes;
}

// ---- 不用递归的两种写法（notebook 第 12、23 格）：大网格上不会爆栈 ----

// 显式栈版的 Part 1
int largest_island_stack(Grid& grid) {
    int R = grid.size();
    if (R == 0) return 0;
    int C = grid[0].size();
    int best = 0;
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] != 0) continue;
            grid[r][c] = 1;
            vector<pair<int, int>> st = {{r, c}};
            int size = 0;
            while (!st.empty()) {
                auto [i, j] = st.back();
                st.pop_back();
                ++size;
                for (int di = -1; di <= 1; ++di)
                    for (int dj = -1; dj <= 1; ++dj) {
                        int ni = i + di, nj = j + dj;
                        if (ni >= 0 && ni < R && nj >= 0 && nj < C && grid[ni][nj] == 0) {
                            grid[ni][nj] = 1;
                            st.push_back({ni, nj});
                        }
                    }
            }
            best = max(best, size);
        }
    return best;
}

// 队列版 flood：接口和递归版一样，可以直接替换
int flood_queue(Grid& g, int r, int c, int from, int to, const Dirs& dirs) {
    int R = g.size(), C = g[0].size();
    if (r < 0 || r >= R || c < 0 || c >= C || g[r][c] != from) return 0;
    g[r][c] = to;
    queue<pair<int, int>> q;
    q.push({r, c});
    int size = 0;
    while (!q.empty()) {
        auto [i, j] = q.front();
        q.pop();
        ++size;
        for (auto [di, dj] : dirs) {
            int ni = i + di, nj = j + dj;
            if (ni >= 0 && ni < R && nj >= 0 && nj < C && g[ni][nj] == from) {
                g[ni][nj] = to;
                q.push({ni, nj});
            }
        }
    }
    return size;
}

bool has_enclave_queue(const Grid& grid) {
    Grid g = pad(grid);
    flood_queue(g, 0, 0, 1, 2, D4);
    for (int i = 0; i < (int)g.size(); ++i)
        for (int j = 0; j < (int)g[i].size(); ++j)
            if (g[i][j] == 2)
                for (auto [di, dj] : D4) flood_queue(g, i + di, j + dj, 0, 1, D8);
    for (const auto& row : g)
        if (find(row.begin(), row.end(), 0) != row.end()) return true;
    return false;
}

int main() {
    Grid ex1 = {
        {0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
        {0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 0, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 0, 0, 0, 1, 1, 1, 1},
        {1, 1, 1, 1, 0, 1, 1, 1, 1, 1},
        {1, 1, 1, 0, 1, 1, 1, 1, 1, 1},
        {1, 1, 0, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 0, 1, 1, 1, 1, 1, 1, 1},
        {0, 1, 1, 1, 1, 1, 1, 1, 1, 0},
    };
    Grid ex2 = {
        {0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
        {0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
        {1, 1, 0, 1, 1, 1, 0, 0, 1, 1},
        {1, 1, 0, 1, 0, 1, 0, 1, 1, 1},
        {1, 1, 0, 1, 1, 1, 0, 1, 1, 1},
        {1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
        {1, 1, 0, 1, 1, 1, 1, 1, 1, 1},
        {0, 1, 1, 1, 1, 1, 1, 1, 1, 0},
    };
    Grid a = ex1, b = ex2, c = ex2;                 // 复制一份再传，原例子不被改动
    cout << largest_island(a) << " expected 8\n";
    cout << largest_island(b) << " expected 16\n";
    cout << largest_island_cells(c).size() << " cells, expected 16\n";
    cout << boolalpha << has_enclave(ex1) << " expected false\n";
    cout << has_enclave(ex2) << " expected true\n";
    for (auto& isl : enclave_islands(ex2))
        for (auto [r, cc] : isl) cout << "enclave cell (" << r << ", " << cc << ") expected (5, 4)\n";
    cout << lake_sizes(ex1).size() << " lakes in ex1, expected 0\n";
    for (int s : lake_sizes(ex2)) cout << "lake size " << s << " expected 8\n";
    return 0;
}
