// 建塔、招募、摧毁：逆向分析两人各自“几步之内能强制赢”。高度以 5 为单位。
// 用法：tower a b first dl    first = H 或 V；dl = −1 表示摧毁不限次数，否则是每人上限
// 输出：H Hero 强制获胜的步数（−1 表示不能）/ V Villain 的
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

int a, b, dl, ND;                                       // ND：摧毁计数的取值个数
const int INF = 1 << 29;

int id(int hH, int wH, int hV, int wV, int tu, int dH, int dV) {
    return ((((((hH * (a + 1) + wH) * b + hV) * (b + 1) + wV) * 2 + tu) * ND + dH) * ND + dV);
}

int main(int argc, char** argv) {
    if (argc < 5) { std::printf("用法：tower a b first dl\n"); return 1; }
    a = std::atoi(argv[1]); b = std::atoi(argv[2]);
    char first = argv[3][0];
    dl = std::atoi(argv[4]);
    ND = dl < 0 ? 1 : dl + 1;
    int N = a * (a + 1) * b * (b + 1) * 2 * ND * ND;
    // 每个状态的后继：-1 表示“这一步直接赢”，-2 表示不存在
    std::vector<std::vector<int>> nx(N);
    std::vector<int> tuOf(N, -1);
    for (int hH = 0; hH < a; ++hH) for (int wH = 1; wH <= a; ++wH)
    for (int hV = 0; hV < b; ++hV) for (int wV = 1; wV <= b; ++wV)
    for (int tu = 0; tu < 2; ++tu) for (int dH = 0; dH < ND; ++dH) for (int dV = 0; dV < ND; ++dV) {
        int s = id(hH, wH, hV, wV, tu, dH, dV);
        tuOf[s] = tu;
        auto& v = nx[s];
        if (tu == 0) {                                   // Hero：建、招、毁
            v.push_back(hH + wH >= a ? -1 : id(hH + wH, wH, hV, wV, 1, dH, dV));
            v.push_back(id(hH, std::min(wH + 1, a), hV, wV, 1, dH, dV));
            if (dl < 0) v.push_back(id(hH, wH, 0, wV, 1, dH, dV));
            else if (dH < dl) v.push_back(id(hH, wH, 0, wV, 1, dH + 1, dV));
        } else {                                         // Villain
            v.push_back(hV + wV >= b ? -1 : id(hH, wH, hV + wV, wV, 0, dH, dV));
            v.push_back(id(hH, wH, hV, std::min(wV + 1, b), 0, dH, dV));
            if (dl < 0) v.push_back(id(0, wH, hV, wV, 0, dH, dV));
            else if (dV < dl) v.push_back(id(0, wH, hV, wV, 0, dH, dV + 1));
        }
    }
    int start = id(0, 1, 0, 1, first == 'H' ? 0 : 1, 0, 0);
    for (int P = 0; P < 2; ++P) {
        std::vector<int> d(N, INF);
        for (int k = 1; k <= 4 * (a + b) + 40; ++k) {
            std::vector<int> add;
            for (int s = 0; s < N; ++s) {
                if (tuOf[s] < 0 || d[s] < INF) continue;
                bool ok;
                if (tuOf[s] == P) {                      // 轮到 P：存在一步赢或走到 k−1 步内赢
                    ok = false;
                    for (int m : nx[s]) if (m == -1 || d[m] <= k - 1) ok = true;
                } else {                                 // 轮到对手：每一步都走到 k−1 步内 P 赢
                    ok = true;
                    for (int m : nx[s]) if (m == -1 || d[m] > k - 1) ok = false;
                }
                if (ok) add.push_back(s);
            }
            for (int s : add) d[s] = k;
        }
        std::printf("%c %d\n", P == 0 ? 'H' : 'V', d[start] >= INF ? -1 : d[start]);
    }
}
