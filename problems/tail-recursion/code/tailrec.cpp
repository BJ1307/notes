// 第 89 题：尾递归在 C++ 里会不会被优化成循环（C++17，只用标准库）。
// 用法：./tailrec WHICH N
//   WHICH = tail    sum_tail(N, 0)：尾递归
//           plain   sum_plain(N)：N + sum_plain(N−1)，不是尾递归（但 GCC -O2 会用"累加器变换"把它也改成循环）
//           raii    sum_raii(N)：递归调用之后还要析构一个 std::string，不是尾调用，编译器无法优化
//           loop    sum_loop(N)：手写循环
// 输出：结果；栈不够时进程会因为段错误（SIGSEGV）被终止
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

long sum_tail(long n, long acc) {
    if (n == 0) return acc;
    return sum_tail(n - 1, acc + n);           // 尾调用：返回值原样返回，当前这一层没有别的事要做
}

long sum_plain(long n) {
    if (n == 0) return 0;
    return n + sum_plain(n - 1);               // 调用之后还要做加法：不是尾调用
}

long sum_raii(long n) {
    std::string guard(32, 'x');                // 一个有析构函数的局部对象（堆上分配 32 字节）
    if (n == 0) return 0;
    return sum_raii(n - 1) + n + static_cast<long>(guard.size()) - 32;   // 调用之后：加法 + guard 的析构
}

long sum_loop(long n) {
    long acc = 0;
    while (n != 0) {                           // 尾递归改写成的循环：参数就是循环变量
        acc += n;
        --n;
    }
    return acc;
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const long n = std::atol(argv[2]);
    long r = 0;
    if (std::strcmp(argv[1], "tail") == 0) r = sum_tail(n, 0);
    else if (std::strcmp(argv[1], "plain") == 0) r = sum_plain(n);
    else if (std::strcmp(argv[1], "raii") == 0) r = sum_raii(n);
    else r = sum_loop(n);
    std::printf("%ld\n", r);
    return 0;
}
