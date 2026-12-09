// 依赖排序（Kahn 算法）的 C++ 版本、测试和测速。
// 编译：g++ -std=c++17 -O2 -Wall -Wextra -o topo topo.cpp && ./topo
#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using Deps = std::unordered_map<std::string, std::unordered_set<std::string>>;
using Clock = std::chrono::steady_clock;

static double g_kahn_ms = 0;   // 只给测速用：最近一次调用里 Kahn 循环本身花的时间

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// 返回所有出现过的字符串，保证每个依赖都排在依赖它的节点前面。有环时抛异常。
std::vector<std::string> dependency_order(const Deps& deps) {
    // 1. 给每个字符串一个整数编号（字符串只在这里哈希一次，后面全用整数）
    std::unordered_map<std::string, int> id;
    std::vector<std::string> name;
    auto get_id = [&](const std::string& s) {
        auto [it, inserted] = id.try_emplace(s, static_cast<int>(name.size()));
        if (inserted) name.push_back(s);
        return it->second;
    };
    for (const auto& [node, ds] : deps) {
        get_id(node);
        for (const auto& d : ds) get_id(d);
    }
    const int n = static_cast<int>(name.size());

    // 2. 建图：边 d -> node 表示"node 依赖 d"
    std::vector<std::vector<int>> dependents(n);   // dependents[d]：哪些节点依赖 d
    std::vector<int> remaining(n, 0);               // remaining[v]：v 还有几个依赖没输出
    for (const auto& [node, ds] : deps) {
        const int v = id[node];
        for (const auto& d : ds) {
            dependents[id[d]].push_back(v);
            ++remaining[v];
        }
    }

    // 3. Kahn：输出数组本身就当队列用，head 之前是已处理的，head 之后是排队中的
    auto t1 = Clock::now();
    std::vector<int> order;
    order.reserve(n);
    for (int v = 0; v < n; ++v)
        if (remaining[v] == 0) order.push_back(v);          // 没有任何依赖的节点先就绪
    for (std::size_t head = 0; head < order.size(); ++head)
        for (int w : dependents[order[head]])
            if (--remaining[w] == 0) order.push_back(w);      // 最后一个依赖也输出了，w 才就绪
    g_kahn_ms = ms_since(t1);

    if (static_cast<int>(order.size()) != n)
        throw std::runtime_error("cycle detected");          // 环上的节点 remaining 永远到不了 0

    std::vector<std::string> result;
    result.reserve(n);
    for (int v : order) result.push_back(std::move(name[v]));
    return result;
}

// ---------- 测试 ----------
bool valid(const Deps& deps, const std::vector<std::string>& out) {
    std::unordered_map<std::string, int> pos;
    for (int i = 0; i < (int)out.size(); ++i)
        if (!pos.emplace(out[i], i).second) return false;    // 不能有重复
    std::unordered_set<std::string> all;
    for (const auto& [v, ds] : deps) {
        all.insert(v);
        for (const auto& d : ds) {
            all.insert(d);
            if (!pos.count(d) || !pos.count(v) || pos[d] > pos[v]) return false;
        }
    }
    return all.size() == out.size();
}

void show(const char* title, const Deps& deps) {
    try {
        auto out = dependency_order(deps);
        std::printf("case,%s,", title);
        for (auto& s : out) std::printf("%s ", s.c_str());
        std::printf(",%s\n", valid(deps, out) ? "valid" : "INVALID");
    } catch (const std::exception& e) {
        std::printf("case,%s,,%s\n", title, e.what());
    }
}

int main() {
    show("example", {{"p", {"c1", "c2"}}, {"c1", {"gc1", "gc2"}}});
    show("uneven depth", {{"p", {"c1", "c2"}}, {"c1", {"g1"}}, {"g1", {"h1"}}});
    show("shared dep", {{"p", {"c1"}}, {"q", {"c1"}}, {"c1", {"g"}}});
    show("cycle", {{"a", {"b"}}, {"b", {"c"}}, {"c", {"a"}}});
    show("self loop", {{"a", {"a"}}});
    show("empty", {});

    // 随机 DAG：只允许编号大的依赖编号小的，所以一定无环
    std::mt19937 rng(1);
    int ok = 0;
    for (int t = 0; t < 200; ++t) {
        int n = 1 + rng() % 60; Deps deps;
        for (int e = 0; e < 3 * n; ++e) {
            int a = rng() % n, b = rng() % n;
            if (a == b) continue;
            if (a < b) std::swap(a, b);
            deps["n" + std::to_string(a)].insert("n" + std::to_string(b));
        }
        ok += valid(deps, dependency_order(deps));
    }
    std::printf("random_valid,%d,200\n", ok);

    // 规模测试：20 万个节点、100 万条边；以及长度 100 万的单链（递归 DFS 会爆栈）
    // 每个规模跑 3 次取最快，输出：名字, 节点数, 边数, 总毫秒, 其中 Kahn 循环毫秒, 是否合法
    for (int which = 0; which < 2; ++which) {
        Deps deps; const int n = which == 0 ? 200000 : 1000000;
        long edges = 0;
        if (which == 0) {
            for (int e = 0; e < 1000000; ++e) {
                int a = rng() % n, b = rng() % n;
                if (a == b) continue;
                if (a < b) std::swap(a, b);
                edges += deps["n" + std::to_string(a)].insert("n" + std::to_string(b)).second;
            }
        } else {
            for (int i = 1; i < n; ++i) deps["n" + std::to_string(i)].insert("n" + std::to_string(i - 1));
            edges = n - 1;
        }
        double best = 1e18, best_kahn = 0; std::size_t nodes = 0; bool good = false;
        for (int rep = 0; rep < 3; ++rep) {
            auto t0 = Clock::now();
            auto out = dependency_order(deps);
            double ms = ms_since(t0);
            if (ms < best) { best = ms; best_kahn = g_kahn_ms; }
            nodes = out.size(); good = valid(deps, out);
        }
        std::printf("bench,%s,%zu,%ld,%.1f,%.1f,%d\n", which == 0 ? "random" : "chain",
                    nodes, edges, best, best_kahn, (int)good);
    }
}
