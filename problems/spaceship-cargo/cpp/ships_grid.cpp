// 太空飞船第 2 部分：给定（估出来的）参数，模拟每个配置、找每艘平均送达最多的那个。
// 和 code/ships.py 的 launch() + best_config() 是同一个模型；随机数不同，所以数值只在噪声范围内一致。
// 编译：g++ -O2 -std=c++17 ships_grid.cpp -o ships_grid
// 运行：./ships_grid lam_a lam_j mu_j sd_j b p_lo p_hi [n]      （不给参数就用真值）
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct Par { double lam_a = 0.85, lam_j = 1.5, mu_j = 34, sd_j = 8, b = 0.01, p_lo = 20, p_hi = 100; };
struct Row { int ff, ast, cannons, hp, cargo; double delivered, survive; };

// 发 n 艘同样配置的船，返回（每艘平均送到的货，生还率）。每个配置都用同一个种子：共同随机数，比较更稳
std::pair<double, double> simulate(const Par& p, int cargo, int hp, int cannons, bool ff, int ast, int n) {
    std::mt19937_64 rng(12345);
    std::poisson_distribution<int> A(p.lam_a), J(p.lam_j), K(std::max(p.b * cargo, 1e-12));
    std::normal_distribution<double> jd(p.mu_j, p.sd_j);
    std::uniform_real_distribution<double> pd(p.p_lo, p.p_hi), u(0, 1);
    const double f = std::pow(0.9, cannons);
    double total = 0; int alive = 0;
    for (int i = 0; i < n; ++i) {
        int a = A(rng), j = J(rng), k = cargo > 0 ? K(rng) : 0;
        double dmg = 0, keep = cargo;
        for (int t = 0; t < j; ++t) { double d = std::max(0.0, jd(rng)); if (!ff) dmg += d; }  // 力场：碎片照样来，但不掉血
        for (int t = 0; t < k; ++t) { dmg += pd(rng) * f; keep *= (u(rng) < 0.5 ? 0.7 : 0.3); }  // 每次海盗抢走 30% 或 70%
        if (a <= ast && dmg < hp) { ++alive; total += std::floor(keep); }
    }
    return {total / n, double(alive) / n};
}

int main(int argc, char** argv) {
    Par p;
    if (argc >= 8) {
        double* v[] = {&p.lam_a, &p.lam_j, &p.mu_j, &p.sd_j, &p.b, &p.p_lo, &p.p_hi};
        for (int i = 0; i < 7; ++i) *v[i] = std::atof(argv[i + 1]);
    }
    int n = argc >= 9 ? std::atoi(argv[8]) : 20000;
    std::vector<Row> rows;
    for (int ff = 0; ff <= 1; ++ff)                                    // 力场 100
        for (int ast = 0; ast <= 4; ++ast)                             // 推进器 20
            for (int c = 0; c <= 8; ++c) {                             // 火炮 5
                int left = 300 - 100 * ff - 20 * ast - 5 * c;
                for (int hp = 5; hp <= left; hp += 5) {                // HP 每 5 一档，剩下的全装货
                    auto [e, s] = simulate(p, left - hp, hp, c, ff, ast, n);
                    rows.push_back({ff, ast, c, hp, left - hp, e, s});
                }
            }
    std::sort(rows.begin(), rows.end(), [](const Row& x, const Row& y) { return x.delivered > y.delivered; });
    std::printf("forcefield,ast,cannons,hp,cargo,delivered,survive\n");
    for (int i = 0; i < 10 && i < (int)rows.size(); ++i)
        std::printf("%d,%d,%d,%d,%d,%.4f,%.4f\n", rows[i].ff, rows[i].ast, rows[i].cannons, rows[i].hp, rows[i].cargo,
                    rows[i].delivered, rows[i].survive);
}
