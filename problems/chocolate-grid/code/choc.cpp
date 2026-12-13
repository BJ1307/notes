// 巧克力网格：枚举吃掉 k 块的所有组合（位掩码），用搜索数剩下几块，输出块数的分布。
// 用法：choc R C k    输出每行：块数 吃法数；最后一行 total 总数
#include <cstdio>
#include <cstdlib>
#include <vector>

int R, C;

int pieces(const std::vector<char>& eaten) {
    std::vector<char> seen(R * C, 0);
    int n = 0;
    std::vector<int> st;
    for (int s = 0; s < R * C; ++s) {
        if (eaten[s] || seen[s]) continue;
        ++n; seen[s] = 1; st.push_back(s);
        while (!st.empty()) {
            int v = st.back(); st.pop_back();
            int r = v / C, c = v % C;
            const int dr[4] = {1, -1, 0, 0}, dc[4] = {0, 0, 1, -1};
            for (int d = 0; d < 4; ++d) {
                int nr = r + dr[d], nc = c + dc[d];
                if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
                int u = nr * C + nc;
                if (!eaten[u] && !seen[u]) { seen[u] = 1; st.push_back(u); }
            }
        }
    }
    return n;
}

int main(int argc, char** argv) {
    R = argc > 1 ? std::atoi(argv[1]) : 3; C = argc > 2 ? std::atoi(argv[2]) : 10;
    int k = argc > 3 ? std::atoi(argv[3]) : 3;
    std::vector<long> cnt(R * C + 1, 0);
    std::vector<int> idx(k);
    for (int i = 0; i < k; ++i) idx[i] = i;                // 字典序枚举 k 元组合
    long total = 0;
    while (true) {
        std::vector<char> eaten(R * C, 0);
        for (int i : idx) eaten[i] = 1;
        ++cnt[pieces(eaten)]; ++total;
        int i = k - 1;
        while (i >= 0 && idx[i] == R * C - k + i) --i;
        if (i < 0) break;
        ++idx[i];
        for (int j = i + 1; j < k; ++j) idx[j] = idx[j - 1] + 1;
    }
    for (int p = 0; p <= R * C; ++p) if (cnt[p]) std::printf("%d %ld\n", p, cnt[p]);
    std::printf("total %ld\n", total);
}
