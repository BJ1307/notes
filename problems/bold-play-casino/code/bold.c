/* 百家乐和欧式轮盘的最优下注：从 x 出发、目标 G（网格单位），最大化到达 G 的概率。只用来核对页面里的手算。
   赌注：百家乐庄（赢付 0.95）、百家乐闲（赢付 1），和局退回本金；轮盘押 m 个号码（m = 1..35），
   赢的概率 m/37，赢了拿回 36/m 倍本金（利润 (36 − m)/m 倍）。利润向下取整到网格。
   用法：bold G iters → 打印 n = 1..8 时的最优概率和第一步。 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
int main(int argc, char **argv) {
    int G = argc > 1 ? atoi(argv[1]) : 1680, iters = argc > 2 ? atoi(argv[2]) : 400;
    double BW = 0.458597, PW = 0.446247;          /* 8 副牌：庄赢、闲赢（和局 0.095156） */
    int NT = 2 + 35;
    double *V = calloc(G + 1, sizeof(double));
    int *bt = calloc(G + 1, sizeof(int)), *bs = calloc(G + 1, sizeof(int));
    V[G] = 1.0;
    double pw[37], pl[37], mult[37];
    pw[0] = BW; pl[0] = PW; mult[0] = 0.95;        /* 庄 */
    pw[1] = PW; pl[1] = BW; mult[1] = 1.0;         /* 闲 */
    for (int m = 1; m <= 35; m++) { pw[1 + m] = m / 37.0; pl[1 + m] = 1 - m / 37.0; mult[1 + m] = (36.0 - m) / m; }
    for (int it = 0; it < iters; it++) {
        double change = 0;
        for (int w = G - 1; w >= 1; w--) {
            double best = V[w]; int bt0 = bt[w], bs0 = bs[w];
            for (int t = 0; t < NT; t++) {
                double tot = pw[t] + pl[t];
                for (int s = 1; s <= w; s++) {
                    int up = w + (int)floor(s * mult[t] + 1e-9);
                    if (up > G) up = G;
                    double v = (pw[t] * V[up] + pl[t] * V[w - s]) / tot;
                    if (v > best + 1e-15) { best = v; bt0 = t; bs0 = s; }
                    if (up == G) break;            /* 再加注只会多亏 */
                }
            }
            if (best - V[w] > change) change = best - V[w];
            V[w] = best; bt[w] = bt0; bs[w] = bs0;
        }
        if (change < 1e-13) { fprintf(stderr, "converged after %d sweeps\n", it + 1); break; }
    }
    for (int n = 1; n <= 8; n++) {
        int x = G / n;
        printf("%d %.6f %d %d\n", n, V[x], bt[x], bs[x]);
    }
    if (argc > 3) { for (int w = 0; w <= G; w++) printf("V %d %.8f %d %d\n", w, V[w], bt[w], bs[w]); }
    return 0;
}
