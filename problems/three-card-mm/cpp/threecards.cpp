// 三人抽牌做市：模拟三种报价策略（learn / greedy / hybrid），实数和整数报价，每局 K 轮、每轮给三个人各报一次。
// 规则和 code/threecards.py 一样：v = c + 11，v > m 买、v < m 卖、v = m 随机。
// 用法：./threecards GAMES SEED KMAX   输出每行：K real(1/0) 策略 平均 标准差
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

const double EPS = 1e-6;
std::mt19937_64 rng;
double unif() { return (rng() >> 11) * (1.0 / 9007199254740992.0); }

struct Post { double w[11]; };   // w[c]，c = 1..10

int support(const Post& p) { int n = 0; for (int c = 1; c <= 10; ++c) n += p.w[c] > 0; return n; }
double total(const Post& p) { double t = 0; for (int c = 1; c <= 10; ++c) t += p.w[c]; return t; }
double meanp(const Post& p) { double t = 0; for (int c = 1; c <= 10; ++c) t += c * p.w[c]; return t / total(p); }
void resp(int c, double m, double& pb, double& ps) {
    double v = c + 11;
    if (v > m + 1e-12) { pb = 1; ps = 0; } else if (v < m - 1e-12) { pb = 0; ps = 1; } else { pb = ps = 0.5; }
}
double ev(double m, const Post& p, double mo) {
    double e = 0;
    for (int c = 1; c <= 10; ++c) if (p.w[c] > 0) {
        double pb, ps; resp(c, m, pb, ps);
        double es = c + mo;
        e += p.w[c] * (pb * (m - es) + ps * (es - m));
    }
    return e / total(p);
}
Post upd(const Post& p, double m, bool buy) {
    Post q;
    for (int c = 0; c <= 10; ++c) q.w[c] = 0;
    for (int c = 1; c <= 10; ++c) if (p.w[c] > 0) { double pb, ps; resp(c, m, pb, ps); q.w[c] = p.w[c] * (buy ? pb : ps); }
    return q;
}
std::vector<double> quotes(bool real) {
    std::vector<double> q;
    for (int k = 11; k <= 22; ++k) { if (real) { q.push_back(k - EPS); q.push_back(k + EPS); } else q.push_back(k); }
    return q;
}
double search_quote(const Post& p, bool real) {
    std::vector<int> cs; for (int c = 1; c <= 10; ++c) if (p.w[c] > 0) cs.push_back(c);
    double tot = total(p), acc = 0; int t = cs[0];
    for (int c : cs) { acc += p.w[c]; if (acc * 2 >= tot - 1e-12) { t = c; break; } }
    if (real) { if (t == cs.back()) t = cs[cs.size() - 2]; return t + 11.5; }
    return cs.size() > 2 ? t + 11 : cs[0] + 11;
}
bool informative(const Post& p, double m) {
    double pb = 0, ps = 0;
    for (int c = 1; c <= 10; ++c) if (p.w[c] > 0) { double b, s; resp(c, m, b, s); pb += p.w[c] * b; ps += p.w[c] * s; }
    if (pb <= 0 || ps <= 0) return false;
    int n = support(p);
    return support(upd(p, m, true)) < n || support(upd(p, m, false)) < n;
}
double greedy_quote(const Post& p, double mo, bool real) {
    auto q = quotes(real);
    double best = -1e18; for (double m : q) best = std::fmax(best, ev(m, p, mo));
    double bm = 0, binfo = -1e18, tot = total(p);
    for (double m : q) if (ev(m, p, mo) > best - 1e-9) {
        double pb = 0; for (int c = 1; c <= 10; ++c) if (p.w[c] > 0) { double b, s; resp(c, m, b, s); pb += p.w[c] * b; }
        double info = -std::fabs(pb / tot - 0.5);
        if (info > binfo + 1e-12) { binfo = info; bm = m; }
    }
    return bm;
}
double exploit(int v, int S, bool real) {
    if (real) return S < v ? v - EPS : v + EPS;
    if (S <= v - 1) return v - 1;
    if (S >= v + 1) return v + 1;
    return v;
}

double play(const int cards[3], int K, bool real, int strat) {   // strat 0 learn, 1 greedy, 2 hybrid
    int S = cards[0] + cards[1] + cards[2];
    Post post[3];
    for (auto& p : post) { p.w[0] = 0; for (int c = 1; c <= 10; ++c) p.w[c] = 1; }
    double pnl = 0;
    for (int r = 0; r < K; ++r) {
        bool known = support(post[0]) == 1 && support(post[1]) == 1 && support(post[2]) == 1;
        for (int i = 0; i < 3; ++i) {
            int v = cards[i] + 11;
            double mo = 0; for (int j = 0; j < 3; ++j) if (j != i) mo += meanp(post[j]);
            double m;
            if (strat == 0 && known) m = exploit(v, S, real);
            else if (strat == 0 && support(post[i]) > 1) m = search_quote(post[i], real);
            else if (strat == 2 && support(post[i]) > (real ? 1 : 2)) {
                double sq = search_quote(post[i], real), bestv = -1e18, bestk = -1e18; m = 0;
                for (double q : quotes(real)) if (informative(post[i], q)) {
                    double e = ev(q, post[i], mo), k2 = -std::fabs(q - sq);
                    if (e > bestv + 1e-9 || (std::fabs(e - bestv) <= 1e-9 && k2 > bestk + 1e-12)) { bestv = e; bestk = k2; m = q; }
                }
            } else m = greedy_quote(post[i], mo, real);
            double pb, ps; resp(cards[i], m, pb, ps);
            bool buy = pb == 1 || (pb == 0.5 && unif() < 0.5);
            pnl += buy ? (m - S) : (S - m);
            post[i] = upd(post[i], m, buy);
        }
    }
    return pnl;
}

int main(int argc, char** argv) {
    long long games = argc > 1 ? std::atoll(argv[1]) : 20000;
    rng.seed(argc > 2 ? std::atoll(argv[2]) : 1);
    int kmax = argc > 3 ? std::atoi(argv[3]) : 8;
    const char* names[3] = {"learn", "greedy", "hybrid"};
    for (int K = 1; K <= kmax; ++K)
        for (int real = 1; real >= 0; --real)
            for (int s = 0; s < 3; ++s) {
                double sum = 0, sq = 0;
                for (long long g = 0; g < games; ++g) {
                    int cards[3] = {(int)(rng() % 10) + 1, (int)(rng() % 10) + 1, (int)(rng() % 10) + 1};
                    double x = play(cards, K, real, s);
                    sum += x; sq += x * x;
                }
                double mu = sum / games, sd = std::sqrt(std::fmax(0.0, sq / games - mu * mu));
                std::printf("%d %d %s %.4f %.4f\n", K, real, names[s], mu, sd);
            }
    return 0;
}
