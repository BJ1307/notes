// 测试用：把 islands.cpp 的 main 改名，换成"从标准输入读网格、输出所有函数结果"的 main。
#define main demo_main
#include "../code/islands.cpp"
#undef main

string fmt(const Cells& c) {
    if (c.empty()) return "-";
    string s;
    for (auto [i, j] : c) s += to_string(i) + "," + to_string(j) + ";";
    return s;
}

int main() {
    int T;
    cin >> T;
    while (T--) {
        int R, C;
        cin >> R >> C;
        Grid g(R, vector<int>(C));
        for (auto& row : g)
            for (auto& v : row) cin >> v;
        Grid a = g, b = g, c = g;
        cout << largest_island(a) << " " << largest_island_stack(b) << " " << fmt(largest_island_cells(c)) << " "
             << has_enclave(g) << " " << has_enclave_queue(g) << " ";
        auto isl = enclave_islands(g);
        if (isl.empty()) cout << "-";
        for (auto& cells : isl) cout << fmt(cells) << "|";
        cout << " ";
        auto lakes = lake_sizes(g);
        if (lakes.empty()) cout << "-";
        for (int s : lakes) cout << s << ",";
        cout << "\n";
    }
}
