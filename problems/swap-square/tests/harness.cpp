// 测试用：每行 "x y"，输出 "a b" 或 "-1"。
#define main demo_main
#include "../code/swap.cpp"
#undef main

int main() {
    string x, y;
    while (cin >> x >> y) {
        auto [a, b] = recover(x, y);
        cout << a << (b.empty() ? "" : " " + b) << "\n";
    }
    return 0;
}
