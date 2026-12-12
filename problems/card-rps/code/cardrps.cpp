// 购买卡牌与石头剪刀布：第二阶段轮流购买用极小极大搜索，第一阶段用动态规划。
// 输出：第一行 V00（开局我的期望收益）；之后 20 行，第 a 行（a = 10..29）是我刚得分时在 (a, b) 的决定：
//   M = 触发严格更好，t = 一样好，. = 触发更差（b = 0..29）
#include <cstdio>
#include <algorithm>

const int WIN = 100, TIE = 50, LOSE = 0;
int beats(int c) { return c == 0 ? 2 : (c == 1 ? 0 : 1); }  // 0 石头 1 布 2 剪刀：c 能赢的牌

int rps(int mine, int theirs) {                               // 用位掩码表示拥有的牌
    if (!mine && !theirs) return TIE;
    if (!theirs) return WIN;
    if (!mine) return LOSE;
    for (int a = 0; a < 3; ++a) if (mine >> a & 1) {          // 我有一张牌能赢对方所有牌
        bool all = true;
        for (int b = 0; b < 3; ++b) if ((theirs >> b & 1) && beats(a) != b) all = false;
        if (all) return WIN;
    }
    return LOSE;                                              // 每张牌只有一份时，否则就是对方赢
}

// 第二阶段轮流购买，返回我的收益；turn = 1 轮到我
int buy(int pm, int po, int mine, int theirs, bool turn, int passes) {
    if (passes == 2) return rps(mine, theirs);
    int pts = turn ? pm : po;
    int best = buy(pm, po, mine, theirs, !turn, passes + 1);  // 不买
    auto better = [&](int v) { best = turn ? std::max(best, v) : std::min(best, v); };
    if (pts >= 30) better(turn ? WIN : LOSE);                 // 立即获胜牌（只要有人买就结束，所以一直都在）
    if (pts >= 10)
        for (int c = 0; c < 3; ++c) {
            if ((mine | theirs) >> c & 1) continue;           // 已经被买走
            if (turn) better(buy(pm - 10, po, mine | 1 << c, theirs, false, 0));
            else better(buy(pm, po - 10, mine, theirs | 1 << c, true, 0));
        }
    return best;
}

double C5[6] = {1, 5, 10, 10, 5, 1};

double trig(int a, int b, bool me) {                          // me 触发，第二阶段对方先买
    double s = 0;
    for (int h = 0; h < 6; ++h) {
        int v = me ? buy(a - 10 + h, b + 5 - h, 1, 0, false, 0)
                   : buy(a + h, b - 10 + 5 - h, 0, 1, true, 0);
        s += C5[h] / 32 * v;
    }
    return s;
}

double V[31][31];

double after(int a, int b, bool meFirst) {                    // 刚抛完，先由刚得分的人选
    if (a >= 30) return WIN;
    if (b >= 30) return LOSE;
    double cont = V[a][b];
    bool second = !meFirst;                                   // second = true 表示后选的是我
    double v2 = cont;
    if ((second ? a : b) >= 10) {
        double tv = trig(a, b, second);
        v2 = second ? std::max(cont, tv) : std::min(cont, tv);
    }
    double v1 = v2;
    if ((meFirst ? a : b) >= 10) {
        double tv = trig(a, b, meFirst);
        v1 = meFirst ? std::max(v2, tv) : std::min(v2, tv);
    }
    return v1;
}

int main() {
    for (int tot = 58; tot >= 0; --tot)
        for (int a = std::max(0, tot - 29); a <= std::min(29, tot); ++a) {
            int b = tot - a;
            V[a][b] = 0.5 * after(a + 1, b, true) + 0.5 * after(a, b + 1, false);
        }
    std::printf("V00 %.6f\n", V[0][0]);
    for (int a = 10; a < 30; ++a) {
        for (int b = 0; b < 30; ++b) {
            double tv = trig(a, b, true), cont = V[a][b];
            if (b >= 10) cont = std::min(cont, trig(a, b, false));
            std::putchar(tv > cont + 1e-9 ? 'M' : (tv > cont - 1e-9 ? 't' : '.'));
        }
        std::putchar('\n');
    }
}
