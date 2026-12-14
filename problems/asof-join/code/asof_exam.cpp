// 考场版：每行是（时间, 代码, 交易所）；查询时间不晚于 t0、代码和交易所都相等的最新一行，输出行号，没有就输出 NONE。
#include <algorithm>
#include <climits>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

struct Row {
    long long ts;
    vector<string> cols;
};

class Asof {
    vector<Row> rows;
    unordered_map<string, vector<pair<long long, int>>> idx;   // 键 → 按 (时间, 行号) 排好的列表
    static string key(const string& a, const string& b) { return a + '\x1f' + b; }

public:
    int add(Row r) {
        int id = (int)rows.size();
        auto& v = idx[key(r.cols[0], r.cols[1])];
        pair<long long, int> e{r.ts, id};
        if (v.empty() or v.back() <= e) v.push_back(e);          // 按时间到达：追加到末尾
        else v.insert(upper_bound(v.begin(), v.end(), e), e);     // 乱序到达：插到正确的位置
        rows.push_back(move(r));
        return id;
    }

    int query(long long t0, const string& x, const string& y) const {   // 没有就返回 -1
        auto it = idx.find(key(x, y));
        if (it == idx.end()) return -1;
        const auto& v = it->second;
        auto p = upper_bound(v.begin(), v.end(), make_pair(t0, INT_MAX));
        return p == v.begin() ? -1 : prev(p)->second;
    }
};

int main() {
    Asof t;
    string cmd, a, b;
    long long ts;
    while (cin >> cmd >> ts >> a >> b) {
        if (cmd == "ROW") {
            t.add({ts, {a, b}});
        } else {
            int r = t.query(ts, a, b);
            if (r < 0) cout << "NONE\n";
            else cout << r << "\n";
        }
    }
}
