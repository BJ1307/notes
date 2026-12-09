// 测试用：每行一组。I 后面 8 个整数；F 后面 8 个实数；D 后面 8 个小数字符串。输出 1 或 0。
#define main demo_main
#include "../code/square.cpp"
#undef main

int main() {
    string mode;
    while (cin >> mode) {
        bool r = false;
        if (mode == "I") {
            array<pair<long long, long long>, 4> p;
            for (auto& [x, y] : p) cin >> x >> y;
            r = is_square_int(p);
        } else if (mode == "F") {
            array<pair<double, double>, 4> p;
            for (auto& [x, y] : p) {
                string sx, sy;
                cin >> sx >> sy;
                x = stod(sx), y = stod(sy);
            }
            r = is_square_float(p);
        } else {
            array<pair<string, string>, 4> p;
            for (auto& [x, y] : p) cin >> x >> y;
            r = is_square_decimal(p);
        }
        cout << r << "\n";
    }
    return 0;
}
