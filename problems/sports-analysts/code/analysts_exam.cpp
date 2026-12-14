// 体育预测考场版（C++）：读训练、测试两个 CSV，推断主场城市，
// 用牛顿法拟合（按时间加权的）逻辑回归，输出各分析师分年代的命中率和测试命中率。
// 用法：./analysts_exam train.csv test.csv 半衰期（年）
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

constexpr int NA = 10;          // 分析师个数
constexpr int D = NA + 2;       // 特征：截距、10 个打分、主场标记
constexpr double YEARS = 60.0;  // 训练集覆盖的年数

struct Row {
    std::string home, away, loc;
    std::array<int, NA> r{};
    int y = 0;
    double at = 0;  // +1 主队城市，-1 客队城市，0 中立
};

static std::vector<Row> read_csv(const char* path) {
    std::ifstream in(path);
    std::string line;
    std::vector<Row> rows;
    std::getline(in, line);  // 表头：sport,home,away,location,a0..a9,home_win
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string f[15];
        for (auto& x : f) std::getline(ss, x, ',');
        Row w;
        w.home = f[1]; w.away = f[2]; w.loc = f[3];
        for (int a = 0; a < NA; ++a) w.r[a] = std::stoi(f[4 + a]);
        w.y = std::stoi(f[14]);
        rows.push_back(w);
    }
    return rows;
}

static std::array<double, D> feat(const Row& w) {
    std::array<double, D> x{};
    x[0] = 1;                                                  // 截距
    for (int a = 0; a < NA; ++a) x[1 + a] = (w.r[a] - 4.5) / 2;  // 打分以 4.5 为中心
    x[D - 1] = w.at;
    return x;
}

// 解 H d = g（高斯消元，H 对称正定，不用选主元也稳定）
static std::array<double, D> solve(std::array<std::array<double, D>, D> H, std::array<double, D> g) {
    for (int i = 0; i < D; ++i)
        for (int k = i + 1; k < D; ++k) {
            double m = H[k][i] / H[i][i];
            for (int j = i; j < D; ++j) H[k][j] -= m * H[i][j];
            g[k] -= m * g[i];
        }
    std::array<double, D> d{};
    for (int i = D - 1; i >= 0; --i) {
        double s = g[i];
        for (int j = i + 1; j < D; ++j) s -= H[i][j] * d[j];
        d[i] = s / H[i][i];
    }
    return d;
}

// 加权逻辑回归：最小化 Σ w·logloss + 0.5·|β|²（截距不罚），和 sklearn 的默认设置一样
static std::array<double, D> fit(const std::vector<Row>& rows, const std::vector<double>& wt) {
    std::array<double, D> b{};
    for (int it = 0; it < 30; ++it) {
        std::array<double, D> g{};
        std::array<std::array<double, D>, D> H{};
        for (size_t n = 0; n < rows.size(); ++n) {
            auto x = feat(rows[n]);
            double z = 0;
            for (int i = 0; i < D; ++i) z += b[i] * x[i];
            double p = 1 / (1 + std::exp(-z));
            for (int i = 0; i < D; ++i) {
                g[i] += wt[n] * (rows[n].y - p) * x[i];
                for (int j = 0; j < D; ++j) H[i][j] += wt[n] * p * (1 - p) * x[i] * x[j];
            }
        }
        for (int i = 1; i < D; ++i) { g[i] -= b[i]; H[i][i] += 1; }  // L2 惩罚
        auto d = solve(H, g);
        double step = 0;
        for (int i = 0; i < D; ++i) { b[i] += d[i]; step = std::fmax(step, std::fabs(d[i])); }
        if (step < 1e-10) break;
    }
    return b;
}

static double accuracy(const std::array<double, D>& b, const std::vector<Row>& rows) {
    int hit = 0;
    for (auto& w : rows) {
        auto x = feat(w);
        double z = 0;
        for (int i = 0; i < D; ++i) z += b[i] * x[i];
        hit += int(z > 0) == w.y;
    }
    return double(hit) / rows.size();
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "用法：%s train.csv test.csv 半衰期\n", argv[0]); return 1; }
    auto train = read_csv(argv[1]), test = read_csv(argv[2]);
    double half = std::atof(argv[3]);

    // 主场城市 = 这支队做主队时最常见的比赛地点
    std::map<std::string, std::map<std::string, int>> cnt;
    for (auto& w : train) cnt[w.home][w.loc]++;
    std::map<std::string, std::string> city;
    for (auto& [team, m] : cnt) {
        int best = -1;
        for (auto& [loc, c] : m) if (c > best) { best = c; city[team] = loc; }
    }
    auto mark = [&](std::vector<Row>& rows) {
        for (auto& w : rows) {
            auto h = city.find(w.home), a = city.find(w.away);
            w.at = (h != city.end() and h->second == w.loc) - (a != city.end() and a->second == w.loc);
        }
    };
    mark(train); mark(test);

    // 每个分析师分 6 段（约 10 年一段）的命中率：打分 >= 5 就算押主队
    const size_t n = train.size();
    std::printf("段  ");
    for (int a = 0; a < NA; ++a) std::printf("  a%d ", a);
    std::printf("\n");
    for (int seg = 0; seg < 6; ++seg) {
        size_t lo = seg * n / 6, hi = (seg + 1) * n / 6;
        std::printf("%d   ", seg + 1);
        for (int a = 0; a < NA; ++a) {
            int hit = 0;
            for (size_t i = lo; i < hi; ++i) hit += int(train[i].r[a] >= 5) == train[i].y;
            std::printf(" %.2f", double(hit) / (hi - lo));
        }
        std::printf("\n");
    }

    // 两个模型：同等权重；按“离现在几年”指数衰减（第 i 行约在第 i/n*60 年）
    std::vector<double> flat(n, 1.0), decay(n);
    for (size_t i = 0; i < n; ++i) decay[i] = std::pow(0.5, (YEARS - YEARS * i / n) / half);
    std::printf("逻辑回归，60 年同等权重：测试命中率 %.4f\n", accuracy(fit(train, flat), test));
    std::printf("逻辑回归，半衰期 %g 年：测试命中率 %.4f\n", half, accuracy(fit(train, decay), test));
    return 0;
}
