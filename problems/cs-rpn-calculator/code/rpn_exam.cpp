// 逆波兰计算器（C++ 考场版）。编译运行：g++ -std=c++17 -O2 -Wall -Wextra -o rpn rpn_exam.cpp && ./rpn 1 2 3 '*' +
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Args = std::vector<double>;
struct Op {
    std::size_t arity;                          // 吃几个数
    std::function<double(const Args&)> f;       // 参数按书写顺序
};

const std::unordered_map<std::string, Op> OPS = {
    {"+", {2, [](const Args& a) { return a[0] + a[1]; }}},
    {"-", {2, [](const Args& a) { return a[0] - a[1]; }}},
    {"*", {2, [](const Args& a) { return a[0] * a[1]; }}},
    {"/", {2, [](const Args& a) { return a[0] / a[1]; }}},
    {"neg", {1, [](const Args& a) { return -a[0]; }}},
    {"sqrt", {1, [](const Args& a) { return std::sqrt(a[0]); }}},
    {"pi", {0, [](const Args&) { return 3.1415926; }}},
};

double parse_number(const std::string& t) {
    std::size_t used = 0;
    double v = 0;
    try {
        v = std::stod(t, &used);                // 不是数字或超出范围时抛异常
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != t.size()) throw std::invalid_argument("不认识的记号 '" + t + "'");
    return v;
}

double rpn(const std::vector<std::string>& tokens) {
    std::vector<double> stack;
    for (const std::string& t : tokens) {
        const auto it = OPS.find(t);
        if (it != OPS.end()) {
            const Op& op = it->second;
            if (stack.size() < op.arity)
                throw std::runtime_error("'" + t + "' 需要 " + std::to_string(op.arity) +
                                         " 个数，栈里只有 " + std::to_string(stack.size()) + " 个");
            Args args(stack.end() - op.arity, stack.end());   // 栈顶 k 个，保持书写顺序
            stack.resize(stack.size() - op.arity);
            stack.push_back(op.f(args));
        } else {
            stack.push_back(parse_number(t));
        }
    }
    if (stack.size() != 1)
        throw std::runtime_error("结束时栈里有 " + std::to_string(stack.size()) + " 个数");
    return stack[0];
}

int main(int argc, char** argv) {
    const std::vector<std::string> tokens(argv + 1, argv + argc);
    try {
        std::printf("%.17g\n", rpn(tokens));
    } catch (const std::exception& e) {
        std::printf("错误：%s\n", e.what());
        return 1;
    }
}
