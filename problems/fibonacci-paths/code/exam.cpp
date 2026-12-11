// 考场版：DAG 上数 Fibonacci 路径（答案对 MOD 取模）。按拓扑序递推，O(V + E) 期望时间。
#include <cstdio>
#include <iostream>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;
const long long MOD = 1'000'000'007;

long long countFibPaths(int n, const vector<long long>& value, const vector<pair<int, int>>& edges) {
    vector<vector<int>> out(n);
    vector<int> indeg(n, 0), order;
    for (auto [u, v] : edges) { out[u].push_back(v); ++indeg[v]; }
    queue<int> q;
    for (int i = 0; i < n; ++i) if (indeg[i] == 0) q.push(i);
    while (!q.empty()) {                                  // Kahn 拓扑排序
        int u = q.front(); q.pop(); order.push_back(u);
        for (int v : out[u]) if (--indeg[v] == 0) q.push(v);
    }
    if ((int)order.size() != n) return -1;                // 有环：路径无穷多
    vector<long long> F(n, 0), S(n, 0);                   // 进入 v 的所有路径数 / 其中没有三元组的
    vector<unordered_map<long long, long long>> G(n);     // 进入 v 的“无三元组”路径，按上一个点的值分组
    long long ans = edges.size() % MOD;                   // 单边路径
    for (int v : order)
        for (int w : out[v]) {
            long long f = (1 + F[v]) % MOD;               // 以 v→w 结尾的路径
            auto it = G[v].find(value[w] - value[v]);     // 上一个点 u 满足 value[u] + value[v] = value[w]
            long long bad = it == G[v].end() ? 0 : it->second;
            long long g = ((1 + S[v] - bad) % MOD + MOD) % MOD;   // 以 v→w 结尾、没有三元组的
            ans = ((ans + f - g) % MOD + MOD) % MOD;
            F[w] = (F[w] + f) % MOD;
            S[w] = (S[w] + g) % MOD;
            G[w][value[v]] = (G[w][value[v]] + g) % MOD;
        }
    return ans;
}

int main() {                                              // 测试用：n m，n 个值，m 条边
    int n, m; cin >> n >> m;
    vector<long long> val(n);
    for (auto& x : val) cin >> x;
    vector<pair<int, int>> e(m);
    for (auto& [u, v] : e) cin >> u >> v;
    printf("%lld\n", countFibPaths(n, val, e));
}
