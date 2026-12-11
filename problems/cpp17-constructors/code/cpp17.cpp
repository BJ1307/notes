// 第 81 题（下）：C++17 的常用新特性，每个都配一个能跑的小例子；最后比一比三种把字符串解析成价格的方法。
// 用法：./cpp17 demo          逐个演示
//       ./cpp17 bench N       解析 N 个价格字符串：std::stringstream、std::stod、std::from_chars 各用多久
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <variant>
#include <vector>

namespace venue::nyse {                                 // 嵌套命名空间一次写完（C++17）
inline constexpr double tick = 0.01;                    // inline 变量：放在头文件里也只有一份
}

// 折叠表达式：把参数包用 + 折起来
template <typename... Ts>
auto sum_all(Ts... xs) { return (xs + ... + 0); }

// if constexpr：编译期分支，没选中的分支不会被实例化
template <typename T>
std::string describe(const T& x) {
    if constexpr (std::is_integral_v<T>) return "integer " + std::to_string(x);
    else if constexpr (std::is_floating_point_v<T>) return "floating " + std::to_string(x);
    else return "other: " + std::string(x);
}

// std::optional：可能没有结果
std::optional<double> parse_price(std::string_view s) {
    double v = 0;
    auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);    // 结构化绑定 + from_chars
    if (ec != std::errc() || ptr != s.data() + s.size()) return std::nullopt;
    return v;
}

// std::variant + std::visit：类型安全的"联合体"，例如一条行情消息可能是三种之一
struct Add { long id; double px; int qty; };
struct Cancel { long id; };
struct Trade { double px; int qty; };
using Msg = std::variant<Add, Cancel, Trade>;
template <class... Fs> struct overloaded : Fs... { using Fs::operator()...; };   // 把几个 lambda 合成一个重载集
template <class... Fs> overloaded(Fs...) -> overloaded<Fs...>;                    // 推导指引（C++17）

[[nodiscard]] int must_use() { return 42; }               // 忽略返回值会报警告

void demo() {
    std::printf("[structured bindings + if-init]\n");
    std::map<std::string, int> pos{{"AAPL", 100}, {"MSFT", -50}};
    for (const auto& [sym, qty] : pos) std::printf("  %s %d\n", sym.c_str(), qty);
    if (auto it = pos.find("AAPL"); it != pos.end()) std::printf("  found AAPL -> %d\n", it->second);

    std::printf("[try_emplace / insert_or_assign]\n");
    auto [it2, inserted] = pos.try_emplace("AAPL", 999);   // 已存在：什么都不做
    std::printf("  try_emplace inserted=%d value=%d\n", inserted, it2->second);
    pos.insert_or_assign("AAPL", 999);
    std::printf("  after insert_or_assign: %d\n", pos["AAPL"]);

    std::printf("[std::optional + std::from_chars]\n");
    for (std::string_view s : {"101.25", "abc", "99.5x"}) {
        if (auto p = parse_price(s)) std::printf("  '%.*s' -> %.2f\n", static_cast<int>(s.size()), s.data(), *p);
        else std::printf("  '%.*s' -> nullopt\n", static_cast<int>(s.size()), s.data());
    }

    std::printf("[std::string_view: no copy, just pointer + length]\n");
    std::string line = "AAPL,NYSE,101.25,300";
    std::string_view sv = line;
    std::string_view sym = sv.substr(0, sv.find(','));    // 子串也不拷贝
    std::printf("  symbol view = %.*s (size %zu)\n", static_cast<int>(sym.size()), sym.data(), sym.size());

    std::printf("[std::variant + std::visit]\n");
    std::vector<Msg> msgs{Add{1, 101.25, 300}, Trade{101.25, 100}, Cancel{1}};
    for (const auto& m : msgs)
        std::visit(overloaded{[](const Add& a) { std::printf("  add id=%ld %d@%.2f\n", a.id, a.qty, a.px); },
                              [](const Cancel& c) { std::printf("  cancel id=%ld\n", c.id); },
                              [](const Trade& t) { std::printf("  trade %d@%.2f\n", t.qty, t.px); }},
                   m);

    std::printf("[fold expressions / if constexpr / CTAD]\n");
    std::printf("  sum_all(1, 2, 3, 4) = %d\n", sum_all(1, 2, 3, 4));
    std::printf("  %s | %s\n", describe(7).c_str(), describe(2.5).c_str());
    std::pair p{1, 2.5};                                   // 类模板参数推导：不用写 std::pair<int, double>
    std::vector v{1, 2, 3};                                // std::vector<int>
    std::printf("  pair<%s, %s>, vector size %zu\n", typeid(p.first).name(), typeid(p.second).name(), v.size());

    std::printf("[std::clamp / std::gcd / inline variable]\n");
    std::printf("  clamp(105, 90, 100) = %d, gcd(12, 18) = %d, nyse tick = %.2f\n", std::clamp(105, 90, 100), std::gcd(12, 18), venue::nyse::tick);
    [[maybe_unused]] int unused_ok = must_use();           // 用了返回值；[[maybe_unused]] 让"没用到"不报警告
}

void bench(int n) {
    std::vector<std::string> strs;
    strs.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) strs.push_back(std::to_string(100 + (i * 37 % 10000) / 100.0));   // "100.370000" 这样的字符串
    using clk = std::chrono::steady_clock;
    auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    double s1 = 0, s2 = 0, s3 = 0;
    auto t0 = clk::now();
    for (const auto& s : strs) { std::istringstream in(s); double v; in >> v; s1 += v; }   // 最慢：流、locale
    auto t1 = clk::now();
    for (const auto& s : strs) s2 += std::stod(s);                                       // 中间：strtod，受 locale 影响
    auto t2 = clk::now();
    for (const auto& s : strs) { double v; std::from_chars(s.data(), s.data() + s.size(), v); s3 += v; }   // 最快：不分配、不管 locale
    auto t3 = clk::now();
    std::printf("n %d sum_equal %d ms_stringstream %.2f ms_stod %.2f ms_from_chars %.2f\n", n,
                static_cast<int>(s1 == s2 && s2 == s3), ms(t1 - t0), ms(t2 - t1), ms(t3 - t2));
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "bench") == 0) bench(argc >= 3 ? std::atoi(argv[2]) : 1000000);
    else demo();
    return 0;
}
