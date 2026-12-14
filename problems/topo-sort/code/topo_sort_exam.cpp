#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using Deps = std::map<std::string, std::set<std::string>>;

std::vector<std::string> dependency_order(const Deps& deps) {
    std::map<std::string, int> remaining;
    std::map<std::string, std::vector<std::string>> dependents;
    for (const auto& [node, ds] : deps) {
        remaining[node];
        for (const auto& d : ds) {
            remaining[d];
            ++remaining[node];
            dependents[d].push_back(node);
        }
    }
    std::vector<std::string> order;
    for (const auto& [v, r] : remaining)
        if (r == 0) order.push_back(v);
    for (std::size_t i = 0; i < order.size(); ++i) {
        auto it = dependents.find(order[i]);
        if (it == dependents.end()) continue;
        for (const auto& w : it->second)
            if (--remaining[w] == 0) order.push_back(w);
    }
    if (order.size() != remaining.size()) throw std::runtime_error("cycle");
    return order;
}

int main() {
    Deps deps = {{"p", {"c1", "c2"}}, {"c1", {"gc1", "gc2"}}};
    for (const auto& v : dependency_order(deps)) std::printf("%s ", v.c_str());
    std::printf("\n");
    try {
        dependency_order({{"a", {"b"}}, {"b", {"a"}}});
    } catch (const std::runtime_error& e) {
        std::printf("%s\n", e.what());
    }
    return 0;
}
