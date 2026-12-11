// 考场版：0 是陆地、1 是水；岛按 8 方向连通。显式栈，O(R·C)。
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <utility>
#include <vector>
using namespace std;
using Grid = vector<vector<int>>;

const int D8[8][2] = {{-1,-1},{-1,0},{-1,1},{0,-1},{0,1},{1,-1},{1,0},{1,1}};
const int D4[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};

template <size_t K>
int fill(Grid& g, int i, int j, int from, int to, const int (&dirs)[K][2]) {
    const int R = g.size(), C = R ? g[0].size() : 0;
    if (i < 0 || i >= R || j < 0 || j >= C || g[i][j] != from) return 0;
    g[i][j] = to;
    vector<pair<int, int>> st{{i, j}};
    int n = 0;
    while (!st.empty()) {
        auto [a, b] = st.back(); st.pop_back(); ++n;
        for (auto& d : dirs) {
            int x = a + d[0], y = b + d[1];
            if (x >= 0 && x < R && y >= 0 && y < C && g[x][y] == from) { g[x][y] = to; st.push_back({x, y}); }
        }
    }
    return n;
}

int largestIsland(Grid g) {                          // 按值传：不改输入
    int best = 0;
    for (int r = 0; r < (int)g.size(); ++r)
        for (int c = 0; c < (int)g[r].size(); ++c) best = max(best, fill(g, r, c, 0, 1, D8));
    return best;
}

bool hasEnclave(const Grid& grid) {
    const int R = grid.size(), C = R ? grid[0].size() : 0;
    Grid g(R + 2, vector<int>(C + 2, 1));           // 外面包一圈水
    for (int r = 0; r < R; ++r) copy(grid[r].begin(), grid[r].end(), g[r + 1].begin() + 1);
    fill(g, 0, 0, 1, 2, D4);                         // 外海标成 2
    for (int i = 0; i < R + 2; ++i)
        for (int j = 0; j < C + 2; ++j)
            if (g[i][j] == 2) for (auto& d : D4) fill(g, i + d[0], j + d[1], 0, 1, D8);   // 沉掉碰到外海的岛
    for (auto& row : g) if (find(row.begin(), row.end(), 0) != row.end()) return true;
    return false;
}

int main() {                                         // 测试用：R C，然后网格
    int R, C; cin >> R >> C;
    Grid g(R, vector<int>(C));
    for (auto& row : g) for (auto& v : row) cin >> v;
    printf("%d %d\n", largestIsland(g), (int)hasEnclave(g));
}
