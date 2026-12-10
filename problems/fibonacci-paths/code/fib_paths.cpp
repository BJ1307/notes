// 第 47 题：有向图里的 Fibonacci 路径计数（C++）。
// 输入第一行是模式：
//   count     之后 n m，一行 n 个值，m 行边 u v：DAG 上的 O(V+E) 动态规划（精确值和模 1e9+7）
//   brute     同样的输入：DFS 列出所有路径逐条判断（只适合小图）
//   simple    同样的输入，图可以有环：按简单路径计数（状态压缩，n ≤ 20）
//   layered L W   L 层、每层 W 个点、相邻层全连接的 DAG：路径数随 L 指数增长
//   big n m seed  随机 DAG（n 个点、约 m 条边），看运行时间是否线性
#include <array>           // std::array
#include <chrono>          // 计时
#include <cstdint>
#include <cstdio>
#include <functional>      // std::function：递归的 lambda
#include <iostream>
#include <queue>           // std::queue：拓扑排序
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>     // std::is_same_v
#include <unordered_map>   // 哈希表：按前一个点的值分组
#include <vector>

using ll = long long;
using u128 = unsigned __int128;                  // 128 位无符号整数，最大约 3.4e38
const ll MOD = 1'000'000'007LL;

std::string to_string(u128 x) {                   // printf 不支持 128 位，手动转十进制
    if (x == 0) return "0";
    std::string s;
    while (x > 0) { s += static_cast<char>('0' + static_cast<int>(x % 10)); x /= 10; }
    return std::string(s.rbegin(), s.rend());
}

struct Graph {
    int n;
    std::vector<ll> value;
    std::vector<std::vector<int>> out;            // 邻接表：out[u] = u 能直接走到的点
    std::size_t m = 0;
};

Graph read_graph() {
    Graph g; std::size_t m;
    std::cin >> g.n >> m;
    g.value.resize(g.n); g.out.resize(g.n); g.m = m;
    for (auto& v : g.value) std::cin >> v;
    for (std::size_t i = 0; i < m; ++i) { int u, v; std::cin >> u >> v; g.out[u].push_back(v); }
    return g;
}

std::vector<int> topo_order(const Graph& g) {     // Kahn 算法；有环时返回的序列不足 n 个
    std::vector<int> indeg(g.n, 0), order;
    for (int u = 0; u < g.n; ++u) for (int v : g.out[u]) ++indeg[v];
    std::queue<int> q;
    for (int i = 0; i < g.n; ++i) if (indeg[i] == 0) q.push(i);
    while (!q.empty()) {
        int u = q.front(); q.pop(); order.push_back(u);
        for (int v : g.out[u]) if (--indeg[v] == 0) q.push(v);
    }
    return order;
}

// 主方法。T 是计数用的类型：u128（精确，只要不超过 2^128）或者取模的 ll。
// add / sub 告诉函数怎么在这个类型上做加减。
template <class T, class Add, class Sub>
T count_dag(const Graph& g, const std::vector<int>& order, Add add, Sub sub) {
    std::vector<T> F(g.n, T(0)), S(g.n, T(0));                 // 进入 v 的所有边：f 之和、g 之和
    std::vector<std::unordered_map<ll, T>> G(g.n);              // 进入 v 的边，按前一个点的值分组的 g 之和
    T total = T(g.m % MOD);                                     // 先把单边路径数加上（精确类型下 m 也不会被模到）
    if constexpr (std::is_same_v<T, u128>) total = T(g.m);
    for (int v : order) {
        for (int w : g.out[v]) {
            const T f = add(T(1), F[v]);                        // 只走 v→w 一条边，或者接在任何进入 v 的路径后面
            T bad = T(0);                                       // 会在 (u, v, w) 处形成三元组的那部分
            auto it = G[v].find(g.value[w] - g.value[v]);      // 需要 value[u] = value[w] − value[v]
            if (it != G[v].end()) bad = it->second;
            const T gg = sub(add(T(1), S[v]), bad);
            total = add(total, sub(f, gg));                     // 以 v→w 结尾、至少有一个三元组
            F[w] = add(F[w], f);
            S[w] = add(S[w], gg);
            G[w][g.value[v]] = add(G[w][g.value[v]], gg);
        }
    }
    return total;
}

u128 brute(const Graph& g) {                       // 从每个点出发 DFS，逐条判断
    u128 cnt = 0;
    std::vector<int> path;
    std::function<void()> dfs = [&]() {
        for (int w : g.out[path.back()]) {
            path.push_back(w);
            const std::size_t k = path.size();
            bool fib = (k == 2);
            for (std::size_t i = 0; i + 2 < k && !fib; ++i)
                fib = g.value[path[i]] + g.value[path[i + 1]] == g.value[path[i + 2]];
            cnt += fib;
            dfs();
            path.pop_back();
        }
    };
    for (int s = 0; s < g.n; ++s) { path = {s}; dfs(); }
    return cnt;
}

// 可能有环：简单路径（不重复顶点）。状态 (mask, prev, cur, flag)，按 mask 从小到大递推。
u128 count_simple(const Graph& g) {
    const int n = g.n;
    // dp[mask][prev*n + cur][flag]；只有很小的 n 才开得下
    std::vector<std::vector<std::array<u128, 2>>> dp(1u << n, std::vector<std::array<u128, 2>>(n * n, {0, 0}));
    for (int u = 0; u < n; ++u)
        for (int v : g.out[u]) if (u != v) dp[(1u << u) | (1u << v)][u * n + v][0] += 1;
    u128 total = 0;
    for (unsigned mask = 0; mask < (1u << n); ++mask) {         // 加一个点 mask 只会变大，所以按数值顺序处理即可
        for (int p = 0; p < n; ++p)
            for (int v = 0; v < n; ++v)
                for (int flag = 0; flag < 2; ++flag) {
                    const u128 c = dp[mask][p * n + v][flag];
                    if (c == 0) continue;
                    if (__builtin_popcount(mask) == 2 || flag) total += c;
                    for (int w : g.out[v]) {
                        if (mask >> w & 1u) continue;
                        const int nf = flag || (g.value[p] + g.value[v] == g.value[w]);
                        dp[mask | (1u << w)][v * n + w][nf] += c;
                    }
                }
    }
    return total;
}

int main() {
    std::string mode;
    std::cin >> mode;
    auto add128 = [](u128 a, u128 b) { return a + b; };
    auto sub128 = [](u128 a, u128 b) { return a - b; };
    auto addm = [](ll a, ll b) { return (a + b) % MOD; };
    auto subm = [](ll a, ll b) { return ((a - b) % MOD + MOD) % MOD; };   // C++ 的 % 对负数结果为负，要补回来
    if (mode == "count" || mode == "brute" || mode == "simple") {
        Graph g = read_graph();
        if (mode == "count") {
            auto order = topo_order(g);
            if (static_cast<int>(order.size()) != g.n) { std::printf("cycle\n"); return 0; }
            std::printf("exact %s mod %lld\n", to_string(count_dag<u128>(g, order, add128, sub128)).c_str(),
                        count_dag<ll>(g, order, addm, subm));
        } else if (mode == "brute") {
            std::printf("brute %s\n", to_string(brute(g)).c_str());
        } else {
            std::printf("simple %s\n", to_string(count_simple(g)).c_str());
        }
    } else if (mode == "layered") {
        int L, W; std::cin >> L >> W;
        Graph g; g.n = L * W; g.value.resize(g.n); g.out.resize(g.n);
        for (int l = 0; l < L; ++l)
            for (int i = 0; i < W; ++i) {
                g.value[l * W + i] = l + i;
                if (l + 1 < L) for (int j = 0; j < W; ++j) { g.out[l * W + i].push_back((l + 1) * W + j); ++g.m; }
            }
        auto order = topo_order(g);
        std::printf("L %d W %d edges %zu exact %s mod %lld\n", L, W, g.m,
                    to_string(count_dag<u128>(g, order, add128, sub128)).c_str(), count_dag<ll>(g, order, addm, subm));
    } else if (mode == "big") {
        int n; std::size_t m; unsigned long long seed;
        std::cin >> n >> m >> seed;
        std::mt19937_64 rng(seed);
        Graph g; g.n = n; g.value.resize(n); g.out.resize(n);
        for (auto& v : g.value) v = static_cast<ll>(rng() % 20);
        for (std::size_t i = 0; i < m; ++i) {                  // 只从小编号连向大编号，保证无环
            int a = static_cast<int>(rng() % n), b = static_cast<int>(rng() % n);
            if (a == b) continue;
            if (a > b) std::swap(a, b);
            g.out[a].push_back(b); ++g.m;
        }
        auto t0 = std::chrono::steady_clock::now();
        auto order = topo_order(g);
        ll r = count_dag<ll>(g, order, addm, subm);
        auto t1 = std::chrono::steady_clock::now();
        std::printf("n %d edges %zu mod %lld ms %.1f\n", n, g.m, r,
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return 0;
}
