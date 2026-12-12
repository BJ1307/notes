// 世界杯合约：枚举小组赛最后一轮（3^4 种）和淘汰赛（2^4 种），算每支球队合约的期望支付。
// 用法：worldcup [主办国加成 δ]（墨西哥、加拿大的实力加 δ，默认 0）
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

const char* NAME[8] = {"Mexico", "South Korea", "Czechia", "South Africa", "Canada", "Switzerland", "Bosnia", "Qatar"};
const int WINS0[8] = {2, 1, 0, 0, 1, 1, 0, 0};             // 已经赢的场数
const int LAST[4][2] = {{0, 2}, {1, 3}, {4, 5}, {6, 7}};   // 最后一轮：墨西哥-捷克、韩国-南非、加拿大-瑞士、波黑-卡塔尔
const int PRIZE[4] = {100, 75, 50, 25};
double R[8] = {0};                                         // 实力（对数几率）

double sig(double x) { return 1 / (1 + std::exp(-x)); }
double beat(int a, int b) { return sig(R[a] - R[b]); }     // 淘汰赛 a 胜 b 的概率

int main(int argc, char** argv) {
    double d = argc > 1 ? std::atof(argv[1]) : 0.0;
    R[0] = R[4] = d;
    const double DRAW = 1.0 / 3;
    double val[8] = {0};
    for (int code = 0; code < 81; ++code) {                // 每场 0 = 主队胜，1 = 平，2 = 主队负
        int res[4], c = code;
        double p = 1;
        int wins[8];
        for (int t = 0; t < 8; ++t) wins[t] = WINS0[t];
        for (int m = 0; m < 4; ++m) {
            res[m] = c % 3; c /= 3;
            int a = LAST[m][0], b = LAST[m][1];
            double pw = (1 - DRAW) * sig(R[a] - R[b]);
            p *= res[m] == 0 ? pw : res[m] == 1 ? DRAW : (1 - DRAW - pw);
            if (res[m] == 0) wins[a]++;
            if (res[m] == 2) wins[b]++;
        }
        // A 组：墨西哥总是第一；第二名见页面第 4.3 节（捷克、南非都赢时捷克 3/4、南非 1/4）
        int a1 = 0;
        int cand[2]; double pc[2]; int nc;
        if (res[0] != 2) { cand[0] = res[1] != 2 ? 1 : 3; pc[0] = 1; nc = 1; }
        else if (res[1] != 2) { cand[0] = 1; pc[0] = 1; nc = 1; }
        else { cand[0] = 2; pc[0] = 0.75; cand[1] = 3; pc[1] = 0.25; nc = 2; }
        // B 组：加拿大赢或平就是第一
        int b1 = res[2] != 2 ? 4 : 5, b2 = res[2] != 2 ? 5 : 4;
        for (int i = 0; i < nc; ++i) {
            int a2 = cand[i];
            int s[2][2] = {{a1, b2}, {a2, b1}};
            for (int k = 0; k < 16; ++k) {                 // 两场半决赛、决赛、季军赛谁赢
                int w1 = s[0][k & 1], l1 = s[0][1 - (k & 1)];
                int w2 = s[1][(k >> 1) & 1], l2 = s[1][1 - ((k >> 1) & 1)];
                double q = beat(w1, l1) * beat(w2, l2);
                int ch = (k >> 2) & 1 ? w2 : w1, ru = (k >> 2) & 1 ? w1 : w2;
                int th = (k >> 3) & 1 ? l2 : l1, fo = (k >> 3) & 1 ? l1 : l2;
                q *= beat(ch, ru) * beat(th, fo);
                double pr = p * pc[i] * q;
                for (int t = 0; t < 8; ++t) val[t] += pr * 10 * wins[t];
                int place[4] = {ch, ru, th, fo};
                for (int j = 0; j < 4; ++j) val[place[j]] += pr * PRIZE[j];
            }
        }
    }
    double tot = 0;
    for (int t = 0; t < 8; ++t) { std::printf("%-12s %.4f\n", NAME[t], val[t]); tot += val[t]; }
    std::printf("合计         %.4f\n", tot);
}
