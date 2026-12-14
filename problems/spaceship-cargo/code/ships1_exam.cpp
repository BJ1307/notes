// 太空飞船第 1 部分考场版（C++）：读 survivors.csv（只有回来的船），做和 pandas 版一样的三张表。
// 用法：./ships1_exam data/survivors.csv
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct Ship { double hp, cargo; int pirates, asteroids, junk; };

struct Stat {                       // 边读边累加：个数、和、平方和
    int n = 0; double s = 0, ss = 0;
    void add(double x) { ++n; s += x; ss += x * x; }
    double mean() const { return s / n; }
    double sd() const { return n > 1 ? std::sqrt((ss - s * s / n) / (n - 1)) : 0.0; }
};

int main(int argc, char** argv) {
    std::ifstream in(argc > 1 ? argv[1] : "data/survivors.csv");
    std::string line;
    std::getline(in, line);                                  // 表头：hp,cargo,pirates,asteroids,junk
    std::vector<Ship> ships;
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        Ship s; char comma;
        ss >> s.hp >> comma >> s.cargo >> comma >> s.pirates >> comma >> s.asteroids >> comma >> s.junk;
        ships.push_back(s);
    }
    int ast = 0;
    for (const auto& s : ships) ast += s.asteroids;
    std::printf("回来 %zu 艘，asteroids 之和 %d\n", ships.size(), ast);

    // ① 碎片：没遇到海盗、遇到过碎片的船，每次碎片的伤害 = 掉的血 / 次数，按次数分组
    std::map<int, Stat> junk;
    for (const auto& s : ships)
        if (s.pirates == 0 and s.junk > 0) junk[s.junk].add((100 - s.hp) / s.junk);
    std::printf("碎片次数  每次平均  标准差  艘数\n");
    for (const auto& [k, st] : junk) std::printf("%8d  %8.1f  %6.1f  %4d\n", k, st.mean(), st.sd(), st.n);
    double mu_j = junk[1].mean();                            // 1 次的那组几乎没有截断

    // ② 海盗：扣掉估计的碎片伤害，平均到每次海盗，按碎片次数分组
    std::map<int, Stat> pir;
    for (const auto& s : ships)
        if (s.pirates > 0) pir[s.junk].add((100 - s.hp - mu_j * s.junk) / s.pirates);
    std::printf("碎片次数  每次海盗平均  艘数\n");
    for (const auto& [k, st] : pir) std::printf("%8d  %12.1f  %4d\n", k, st.mean(), st.n);

    // ③ 货量分段：回来几艘（发出时每段约 250 艘）、平均遇到几次海盗
    std::vector<Stat> seg(4);
    for (const auto& s : ships) {
        int b = s.cargo <= 50 ? 0 : s.cargo <= 100 ? 1 : s.cargo <= 150 ? 2 : 3;
        seg[b].add(s.pirates);
    }
    std::printf("货量段      回来  平均海盗  生还率\n");
    const char* name[4] = {"[0, 50]", "(50, 100]", "(100, 150]", "(150, 200]"};
    for (int b = 0; b < 4; ++b)
        std::printf("%-10s  %4d  %8.3f  %6.3f\n", name[b], seg[b].n, seg[b].mean(), seg[b].n / 250.0);
}
