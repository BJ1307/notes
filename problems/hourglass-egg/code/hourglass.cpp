// 两个沙漏能量出的时间段：深度优先枚举每个事件时刻的翻法，记录每个时长最早在什么时候能量完。
// 用法：hourglass a b tmax，输出每行：时长 开始 结束
#include <cstdio>
#include <cstdlib>
#include <vector>

int A, B, TMAX;
int bestS[200], bestE[200];

void go(int t, int x, int y, std::vector<int>& ev) {        // x、y：两个沙漏上半部分剩下的沙（分钟）
    for (int e : ev) {                                      // 新的事件时刻 t 和之前的每个事件配对
        int d = t - e;
        if (d > 0 && (bestE[d] < 0 || t < bestE[d])) { bestS[d] = e; bestE[d] = t; }
    }
    ev.push_back(t);
    for (int f = 0; f < 4; ++f) {                           // 翻哪几个：00、01、10、11
        int nx = (f & 1) ? A - x : x, ny = (f & 2) ? B - y : y;
        int dt = 1 << 30;
        if (nx > 0) dt = nx;
        if (ny > 0 && ny < dt) dt = ny;
        if (dt == (1 << 30) || t + dt > TMAX) continue;     // 没有沙漏在漏，或者超出时间上限
        go(t + dt, nx > 0 ? nx - dt : 0, ny > 0 ? ny - dt : 0, ev);
    }
    ev.pop_back();
}

int main(int argc, char** argv) {
    A = argc > 1 ? std::atoi(argv[1]) : 4;
    B = argc > 2 ? std::atoi(argv[2]) : 7;
    TMAX = argc > 3 ? std::atoi(argv[3]) : 30;
    for (int d = 0; d < 200; ++d) bestE[d] = -1;
    std::vector<int> ev;
    go(0, 0, 0, ev);
    for (int d = 1; d <= TMAX; ++d)
        if (bestE[d] >= 0) std::printf("%d %d %d\n", d, bestS[d], bestE[d]);
}
