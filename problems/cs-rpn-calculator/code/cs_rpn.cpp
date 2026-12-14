// 第 341 题：C++ 版的逆波兰计算器。运算符表：名字 → {元数, 函数}；函数收到按书写顺序排好的参数。
// 用法：cs_rpn 1 2 3 '*' +     （每个记号一个命令行参数）
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct Op {
    int arity;                                                   // 吃掉几个数；-1 = 整个栈
    std::function<double(const std::vector<double>&)> f;         // 参数按书写顺序
};

const std::unordered_map<std::string, Op>& table() {
    static const std::unordered_map<std::string, Op> t = {
        {"+", {2, [](const std::vector<double>& a) { return a[0] + a[1]; }}},
        {"-", {2, [](const std::vector<double>& a) { return a[0] - a[1]; }}},
        {"*", {2, [](const std::vector<double>& a) { return a[0] * a[1]; }}},
        {"/", {2, [](const std::vector<double>& a) { return a[0] / a[1]; }}},
        {"^", {2, [](const std::vector<double>& a) { return std::pow(a[0], a[1]); }}},
        {"neg", {1, [](const std::vector<double>& a) { return -a[0]; }}},
        {"sqrt", {1, [](const std::vector<double>& a) { return std::sqrt(a[0]); }}},
        {"pi", {0, [](const std::vector<double>&) { return 3.1415926; }}},   // 截断的 π：0 元运算符
        {"sum", {-1, [](const std::vector<double>& a) { double s = 0; for (double v : a) s += v; return s; }}},
    };
    return t;
}

double parse_number(const std::string& tok) {
    size_t used = 0;
    double v = 0;
    try { v = std::stod(tok, &used); } catch (const std::exception&) { used = 0; }
    if (used == 0 || used != tok.size() || std::isnan(v) || std::isinf(v))   // 必须整串都是数字
        throw std::runtime_error("不认识的记号 '" + tok + "'");
    return v;
}

double evaluate(const std::vector<std::string>& tokens) {
    std::vector<double> st;
    for (const auto& tok : tokens) {
        auto it = table().find(tok);
        if (it == table().end()) { st.push_back(parse_number(tok)); continue; }
        const Op& o = it->second;
        size_t k = o.arity < 0 ? st.size() : size_t(o.arity);
        if (st.size() < k)
            throw std::runtime_error("'" + tok + "' 需要 " + std::to_string(k) + " 个数，栈里只有 " + std::to_string(st.size()) + " 个");
        std::vector<double> args(st.end() - k, st.end());       // 栈顶 k 个，书写顺序
        st.resize(st.size() - k);
        st.push_back(o.f(args));
    }
    if (st.size() != 1) throw std::runtime_error("表达式结束时栈里有 " + std::to_string(st.size()) + " 个数");
    return st[0];
}

int main(int argc, char** argv) {
    std::vector<std::string> tokens(argv + 1, argv + argc);
    try {
        std::printf("%.10g\n", evaluate(tokens));
    } catch (const std::exception& e) {
        std::printf("错误：%s\n", e.what());
        return 1;
    }
}
