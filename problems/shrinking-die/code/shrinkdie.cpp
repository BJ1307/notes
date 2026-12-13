// 面数递减的骰子：倒推求每颗骰子的门槛和价值。
// 用法：shrinkdie 起始面数 K      输出每一行 "面数 门槛 价值"，第一行是第一颗骰子
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    int start = std::atoi(argv[1]), K = std::atoi(argv[2]);
    std::vector<int> faces;
    for (int n = start; n > 0; n -= K) faces.push_back(n);
    std::vector<double> V(faces.size());
    std::vector<int> T(faces.size());
    double c = 0;                                    // 后面一局的价值
    for (int i = int(faces.size()) - 1; i >= 0; --i) {
        int n = faces[i];
        double s = 0;
        int t = n + 1;
        for (int x = n; x >= 1; --x) {
            if (x >= c) { s += x; t = x; }           // 点数不小于后面的价值：拿走
            else s += c;                             // 否则重掷，得到后面的价值
        }
        V[i] = s / n; T[i] = t; c = V[i];
    }
    for (size_t i = 0; i < faces.size(); ++i) std::printf("%d %d %.10f\n", faces[i], T[i], V[i]);
}
