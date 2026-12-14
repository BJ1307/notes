// 考场版的 C++：读 Python 跑出来的三段实验数据，做挑峰、拟合、选配方、比候选、算每天烤多少
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
using namespace std;

vector<vector<double>> read_csv(const string& path) {      // 读 CSV（跳过表头），空格子记成 NaN
    ifstream in(path);
    string line, cell;
    vector<vector<double>> rows;
    getline(in, line);
    while (getline(in, line)) {
        vector<double> r;
        stringstream ss(line);
        while (getline(ss, cell, ',')) r.push_back(cell.empty() ? NAN : stod(cell));
        if (line.back() == ',') r.push_back(NAN);            // 行尾是空格子
        rows.push_back(r);
    }
    return rows;
}

double cdf(double z) { return 0.5 * erfc(-z / sqrt(2.0)); }   // 标准正态分布函数
double ppf(double q) {                                        // 反函数：二分到 1e-12
    double lo = -10, hi = 10;
    while (hi - lo > 1e-12) {
        double mid = (lo + hi) / 2;
        (cdf(mid) < q ? lo : hi) = mid;
    }
    return (lo + hi) / 2;
}

struct Fit { double mu, sd, a; };
// 拟合 y ≈ a·Φ(±(x − μ)/σ)：给定 μ、σ，最好的 a 有公式；再用 Nelder–Mead 在 (μ, σ) 上找残差平方和最小
Fit fit(const vector<double>& x, const vector<double>& y, double mu0, double sd0, int sign) {
    auto sse = [&](double mu, double sd, double* a_out) {
        double gy = 0, gg = 0;
        for (size_t i = 0; i < x.size(); i++) {
            double g = cdf(sign * (x[i] - mu) / sd);
            gy += g * y[i];
            gg += g * g;
        }
        double a = gy / gg, s = 0;
        for (size_t i = 0; i < x.size(); i++) s += pow(y[i] - a * cdf(sign * (x[i] - mu) / sd), 2);
        if (a_out) *a_out = a;
        return s;
    };
    vector<array<double, 3>> v = {{mu0, sd0, 0}, {mu0 * 1.05, sd0, 0}, {mu0, sd0 * 1.05, 0}};
    for (auto& p : v) p[2] = sse(p[0], p[1], nullptr);
    for (int it = 0; it < 2000; it++) {
        sort(v.begin(), v.end(), [](auto& A, auto& B) { return A[2] < B[2]; });
        double cx = (v[0][0] + v[1][0]) / 2, cy = (v[0][1] + v[1][1]) / 2;   // 除最差点外的重心
        auto at = [&](double t) { array<double, 3> p{cx + t * (v[2][0] - cx), cy + t * (v[2][1] - cy), 0};
                                  p[2] = sse(p[0], p[1], nullptr); return p; };
        auto r = at(-1);                                                      // 反射
        if (r[2] < v[0][2]) { auto e = at(-2); v[2] = e[2] < r[2] ? e : r; }  // 扩张
        else if (r[2] < v[1][2]) v[2] = r;
        else {
            auto c = at(0.5);                                                 // 收缩
            if (c[2] < v[2][2]) v[2] = c;
            else for (int j = 1; j < 3; j++) {                                // 整体向最好点收缩
                v[j][0] = (v[j][0] + v[0][0]) / 2; v[j][1] = (v[j][1] + v[0][1]) / 2;
                v[j][2] = sse(v[j][0], v[j][1], nullptr);
            }
        }
    }
    sort(v.begin(), v.end(), [](auto& A, auto& B) { return A[2] < B[2]; });
    double a;
    sse(v[0][0], v[0][1], &a);
    return {v[0][0], v[0][1], a};
}

int main() {
    // ① 比例扫描的数据：每行 (面粉, 黄油, 卖出)；按黄油从高到低、面粉从低到高打印成表
    auto R = read_csv("data/exam_ratio.csv");
    map<double, map<double, double>, greater<double>> tab;
    for (auto& r : R) tab[r[1]][r[0]] = r[2];
    for (auto& [b, row] : tab) {
        printf("b=%.2f:", b);
        for (auto& [f, s] : row) printf("  %.2f→%3.0f", f, s);
        printf("\n");
    }

    // ② 挑峰
    double top_all = 0;
    for (auto& r : R) top_all = max(top_all, r[2]);
    vector<bool> used(R.size(), false);
    vector<pair<double, double>> centres;
    while (true) {
        int pk = -1;
        for (size_t i = 0; i < R.size(); i++)
            if (!used[i] and (pk < 0 or R[i][2] > R[pk][2])) pk = i;
        if (pk < 0 or R[pk][2] < 0.3 * top_all) break;
        double w = 0, sf = 0, sb = 0, pf = R[pk][0], pb = R[pk][1];
        for (size_t i = 0; i < R.size(); i++)
            if (!used[i] and fabs(R[i][0] - pf) <= .051 and fabs(R[i][1] - pb) <= .051) {
                w += R[i][2]; sf += R[i][0] * R[i][2]; sb += R[i][1] * R[i][2];
                used[i] = true;
            }
        pair<double, double> c{sf / w, sb / w};
        bool far = true;
        for (auto& o : centres) far = far and max(fabs(c.first - o.first), fabs(c.second - o.second)) >= .08;
        if (far) centres.push_back(c);
    }
    for (auto& [f, b] : centres) printf("中心 %.3f %.3f %.3f\n", f, b, 1 - f - b);

    // ③ 拟合，再在 (质量, 价格) 网格上挑利润最高的
    auto S = read_csv("data/exam_curves.csv");                 // 每行 (类, 质量, 价格, 卖出)，质量或价格有一个是空的
    const double cost[3] = {.004, .016, .003};
    struct Offer { double profit; int k, m; double p, d; };
    vector<Offer> offers;
    for (int k = 0; k < (int)centres.size(); k++) {
        vector<double> xm, ym, xp, yp;
        for (auto& r : S) if ((int)r[0] == k) {
            if (!isnan(r[1])) { xm.push_back(r[1]); ym.push_back(r[3]); }
            else { xp.push_back(r[2]); yp.push_back(r[3]); }
        }
        Fit fm = fit(xm, ym, 80, 10, +1), fp = fit(xp, yp, 3, 1, -1);
        double top = (fm.a + fp.a) / 2;
        printf("第 %d 类：门槛 %.2f ± %.2f，最高价 %.3f ± %.3f，人数 %.1f\n", k, fm.mu, fm.sd, fp.mu, fp.sd, top);
        auto [f, b] = centres[k];
        double unit_g = f * cost[0] + b * cost[1] + (1 - f - b) * cost[2];   // 每克成本
        for (int m = 50; m <= 140; m++)
            for (int i = 0; i < 120; i++) {
                double p = 1 + 0.05 * i;
                double d = top * cdf((m - fm.mu) / fm.sd) * cdf(-(p - fp.mu) / fp.sd);
                offers.push_back({(p - m * unit_g) * d, k, m, p, d});
            }
    }
    sort(offers.begin(), offers.end(), [](auto& A, auto& B) { return A.profit > B.profit; });
    vector<Offer> fin = {offers[0]};
    for (auto& o : offers) if (o.k != offers[0].k) { fin.push_back(o); break; }
    for (auto& o : fin) printf("候选 利润 %.1f 类 %d %d 克 %.2f 元 需求 %.1f\n", o.profit, o.k, o.m, o.p, o.d);

    // ④ 试做：读每天的盈亏，按候选分组取平均，选大的
    auto T = read_csv("data/exam_trial.csv");
    map<int, pair<double, int>> agg;
    for (auto& r : T) { agg[(int)r[0]].first += r[1]; agg[(int)r[0]].second++; }
    int best = 0;
    for (auto& [i, sn] : agg) {
        printf("候选 %d 试做平均 %.1f\n", i, sn.first / sn.second);
        if (sn.first / sn.second > agg[best].first / agg[best].second) best = i;
    }
    Offer o = fin[best];

    // ⑤ 每天烤多少：卖完的概率 = 成本 / 价格
    auto [f, b] = centres[o.k];
    double g[3] = {f * o.m, b * o.m, (1 - f - b) * o.m};
    double days_cost[2][3] = {{.004, .016, .003}, {.004, .024, .003}};
    for (auto& c : days_cost) {
        double unit = g[0] * c[0] + g[1] * c[1] + g[2] * c[2];
        for (double mult : {1.0, 1.7}) {
            double lam = o.d * mult;
            int n = o.p > unit ? (int)(lam + ppf(1 - unit / o.p) * sqrt(lam)) : 0;
            printf("黄油 %.3f %s 烤 %d\n", c[1], mult > 1 ? "周末" : "平日", n);
        }
    }
}
