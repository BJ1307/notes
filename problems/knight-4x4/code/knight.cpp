// 马的周游：数 R×C 棋盘上所有有向的不重复走遍路线（回溯搜索）。
// 用法：knight R C    输出：路线条数（4×4 是 0）
#include <cstdio>
#include <cstdlib>

int R, C, N;
bool seen[64];
long long cnt = 0;
const int dr[8] = {1, 2, -1, -2, 1, 2, -1, -2}, dc[8] = {2, 1, 2, 1, -2, -1, -2, -1};

void dfs(int r, int c, int depth) {
    if (depth == N) { ++cnt; return; }                   // 走遍了
    for (int k = 0; k < 8; ++k) {
        int nr = r + dr[k], nc = c + dc[k];
        if (nr < 0 || nr >= R || nc < 0 || nc >= C || seen[nr * C + nc]) continue;
        seen[nr * C + nc] = true;
        dfs(nr, nc, depth + 1);
        seen[nr * C + nc] = false;
    }
}

int main(int argc, char** argv) {
    R = argc > 1 ? std::atoi(argv[1]) : 4;
    C = argc > 2 ? std::atoi(argv[2]) : 4;
    N = R * C;
    for (int s = 0; s < N; ++s) { seen[s] = true; dfs(s / C, s % C, 1); seen[s] = false; }
    std::printf("%d %d %lld\n", R, C, cnt);
}
