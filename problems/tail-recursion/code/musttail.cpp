// 拓展：[[clang::musttail]] 要求编译器必须把这个调用变成尾调用；做不到就报错。即使 -O0 也不占栈。
#include <cstdio>
#include <cstdlib>

long sum_must(long n, long acc) {
    if (n == 0) return acc;
    [[clang::musttail]] return sum_must(n - 1, acc + n);
}

int main(int argc, char** argv) {
    const long n = argc > 1 ? std::atol(argv[1]) : 10;
    std::printf("%ld\n", sum_must(n, 0));
}
