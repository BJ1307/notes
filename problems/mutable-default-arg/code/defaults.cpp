// 第 87 题的 C++ 对照：C++ 的默认实参在每一次调用时求值，所以不会有 Python 的那个坑；
// C++ 里和 Python "可变默认值"行为相同的东西是函数里的 static 局部变量。
// 用法：./defaults    依次运行三个演示
#include <cstdio>
#include <string>
#include <vector>

int made = 0;                                          // 记录"新建了几次空列表"
std::vector<std::string> make_book() {
    ++made;
    return {};
}

// 默认实参是一个表达式：每次调用、并且调用方没有传 book 时，才在调用处求值一次
std::vector<std::string> add_order(const std::string& order, std::vector<std::string> book = make_book()) {
    book.push_back(order);
    return book;                                       // 按值返回：调用方拿到自己的一份
}

// static 局部变量：第一次执行到这里时初始化，之后一直存在，所有调用共享——相当于 Python 的可变默认值
std::vector<std::string>& add_order_static(const std::string& order) {
    static std::vector<std::string> book;
    book.push_back(order);
    return book;
}

long fake_clock = 1000;                                // 假的时钟：每次读取加 1，方便看出"有没有重新求值"
long now() { return ++fake_clock; }

std::string log_line(const std::string& msg, long ts = now()) {   // ts 的默认值每次调用都重新求值
    return std::to_string(ts) + " " + msg;
}

void print_book(const char* tag, int k, const std::vector<std::string>& b) {
    std::printf("%s call %d size %zu:", tag, k, b.size());
    for (const auto& s : b) std::printf(" %s", s.c_str());
    std::printf("\n");
}

int main() {
    for (int k = 1; k <= 3; ++k) print_book("default_arg", k, add_order("o" + std::to_string(k)));
    std::printf("make_book called %d times\n", made);
    for (int k = 1; k <= 3; ++k) print_book("static_local", k, add_order_static("o" + std::to_string(k)));
    const std::string a = log_line("A");               // 分成两句：保证先算 A 再算 B
    const std::string b = log_line("B");               // （写在同一个 printf 的参数里，求值顺序是未指定的）
    std::printf("%s\n%s\n", a.c_str(), b.c_str());
    return 0;
}
