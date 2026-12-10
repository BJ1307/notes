// 第 41 题：体积为 V 的无盖鱼缸，表面积最小的尺寸。
// 输入一行：V k x0 y0
//   V  = 体积（原题 1）
//   k  = 底面单位面积的价格是侧面的几倍（原题 1，只算面积）
//   x0 y0 = 牛顿法的起点
// 输出：闭式解、均值不等式的三项、牛顿法每一步、网格搜索、几个变形题的答案。
#include <cmath>      // std::cbrt（立方根）、std::sqrt、std::hypot
#include <cstdio>     // std::printf
#include <iostream>   // std::cin

const double PI = std::acos(-1.0);                       // π = arccos(−1)

// 无盖长方体的表面积：底面 + 四个侧面
double area(double x, double y, double h) { return x * y + 2 * x * h + 2 * y * h; }
// 有盖长方体的表面积：六个面
double closed_area(double x, double y, double h) { return 2 * (x * y + x * h + y * h); }

// 消去 h = V/(xy) 以后的两变量函数 S(x, y) = xy + 2V/y + 2V/x
double S(double x, double y, double V) { return x * y + 2 * V / y + 2 * V / x; }

int main() {
    double V, k, x, y;
    if (!(std::cin >> V >> k >> x >> y)) return 1;      // 读不到四个数就退出

    // 1) 闭式解：k·xy = 2xh = 2yh  =>  x = y = (2V/k)^(1/3)，h = k·x/2
    double xs = std::cbrt(2 * V / k);
    double hs = k * xs / 2;
    std::printf("closed_form %.12f %.12f %.12f\n", xs, hs, k * xs * xs + 4 * xs * hs);
    // 均值不等式的三项（k = 1 时三项都等于 2^(2/3) ≈ 1.5874）
    std::printf("terms %.12f %.12f %.12f\n", k * xs * xs, 2 * xs * hs, 2 * xs * hs);

    // 2) 牛顿法：解 ∇S = 0。梯度 g = (y − 2V/x², x − 2V/y²)，
    //    二阶导数矩阵 H = [[4V/x³, 1], [1, 4V/y³]]（只对 k = 1 的原题写）
    for (int it = 0; it <= 8; ++it) {
        double gx = y - 2 * V / (x * x), gy = x - 2 * V / (y * y);
        std::printf("newton %d %.12f %.12f %.12f %.3e\n", it, x, y, S(x, y, V), std::hypot(gx, gy));
        double a = 4 * V / (x * x * x), d = 4 * V / (y * y * y), b = 1.0;   // H = [[a, b], [b, d]]
        double det = a * d - b * b;                                         // 行列式
        double dx = (-gx * d + b * gy) / det;                               // 克拉默法则解 H·(dx, dy) = −g
        double dy = (-a * gy + b * gx) / det;
        x += dx;                                                            // 走一步
        y += dy;
    }

    // 3) 网格搜索：不用微积分，在 [0.5, 2.5]² 上 401×401 个点里找最小
    double bx = 0, by = 0, bs = 1e300;
    for (int i = 0; i < 401; ++i)
        for (int j = 0; j < 401; ++j) {
            double gx = 0.5 + 2.0 * i / 400, gy = 0.5 + 2.0 * j / 400;
            double s = S(gx, gy, V);
            if (s < bs) { bs = s; bx = gx; by = gy; }
        }
    std::printf("grid %.6f %.6f %.12f\n", bx, by, bs);

    // 4) 镜像：把无盖鱼缸沿顶面翻一份，得到高 2h 的有盖长方体，面积正好翻倍
    std::printf("mirror %.12f %.12f\n", closed_area(xs, xs, 2 * hs), 2 * area(xs, xs, hs));

    // 5) 变形题
    double rc = std::cbrt(V / PI);                                          // 无盖圆柱：h = r，πr³ = V
    std::printf("cylinder %.12f %.12f\n", rc, 3 * PI * rc * rc);
    double rh = std::cbrt(3 * V / (2 * PI));                                // 半球碗：(2/3)πr³ = V
    std::printf("hemisphere %.12f %.12f\n", rh, 2 * PI * rh * rh);
    double hw = std::cbrt(V / 2);                                           // 靠墙：x = 2h，y = h
    std::printf("wall %.12f %.12f %.12f %.12f\n", 2 * hw, hw, hw, 3 * std::cbrt(2 * V * V));
    return 0;
}
