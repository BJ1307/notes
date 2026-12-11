// 考场版：判断 4 个整数点是否构成正方形。坐标到 1e9 时距离平方到 8e18，用 __int128 防溢出。
#include <algorithm>
#include <array>
#include <cstdio>
#include <iostream>
using namespace std;
using P = array<long long, 2>;

bool isSquare(const array<P, 4>& p) {
    array<__int128, 6> d;
    int k = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) {
            __int128 dx = p[i][0] - p[j][0], dy = p[i][1] - p[j][1];
            d[k++] = dx * dx + dy * dy;
        }
    sort(d.begin(), d.end());
    return d[0] > 0 && d[0] == d[3] && d[4] == d[5] && d[4] == 2 * d[0];
}

int main() {                                          // 测试用：每行 8 个整数
    array<P, 4> p;
    while (cin >> p[0][0] >> p[0][1] >> p[1][0] >> p[1][1] >> p[2][0] >> p[2][1] >> p[3][0] >> p[3][1])
        printf("%d\n", (int)isSquare(p));
}
