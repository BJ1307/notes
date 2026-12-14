// 拓展：有析构函数的局部对象时，[[clang::musttail]] 编译不过——编译器明确告诉你这不是尾调用。
#include <string>

long sum_raii(long n, long acc) {
    std::string guard(32, 'x');                      // 递归调用返回之后还要析构它
    if (n == 0) return acc;
    [[clang::musttail]] return sum_raii(n - 1, acc + n);
}

int main() { return static_cast<int>(sum_raii(10, 0)); }
