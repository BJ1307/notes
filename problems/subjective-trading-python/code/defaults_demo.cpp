// C++ 的"默认值"：默认参数每次调用都重新求值（没有 Python 那个坑），
// 但有两个相近的坑：函数内的 static 只初始化一次；虚函数的默认参数按静态类型取。
// 再演示几个"默认就不安全"的地方，以及现在能用的写法。
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

int next_id() {
    static int id = 0;                       // 函数内的 static：只在第一次调用时初始化，之后一直保留
    return ++id;
}

std::vector<int> append_to(int x, std::vector<int> v = {}) {   // 默认参数：每次调用都新建一个空 vector
    v.push_back(x);
    return v;
}

int tag(int t = next_id()) { return t; }     // 默认参数表达式每次调用都求值：next_id() 被调用多次

std::vector<int>& shared_list() {            // 想要 Python 那种"共享的默认列表"，C++ 得明确写 static
    static std::vector<int> v;
    return v;
}

struct Base {
    virtual ~Base() = default;
    virtual std::string greet(std::string who = "base default") const { return "Base(" + who + ")"; }
};
struct Derived : Base {
    std::string greet(std::string who = "derived default") const override { return "Derived(" + who + ")"; }
};

struct Meters { Meters(double v) : v(v) {} double v; };               // 没写 explicit：double 能悄悄变成 Meters
struct SafeMeters { explicit SafeMeters(double v) : v(v) {} double v; };

[[nodiscard]] int send_order() { return -1; }                         // 返回错误码：调用方忽略它，编译器会警告

int classify(int code) {
    int score = 0;
    switch (code) {
    case 0:
        score += 1;
        [[fallthrough]];                     // 故意贯穿到下一个 case：必须写出来，否则 -Wextra 会警告
    case 1:
        score += 10;
        break;
    default:
        score = -1;
    }
    return score;
}

int main() {
    auto a = append_to(1), b = append_to(2);
    std::printf("append_to: [%d] [%d]  (size %zu, %zu)\n", a[0], b[0], a.size(), b.size());
    int t1 = tag(), t2 = tag(), t3 = tag();   // 分开写：printf 的几个参数谁先求值，标准没有规定
    std::printf("tag(): %d %d %d\n", t1, t2, t3);
    shared_list().push_back(1); shared_list().push_back(2);
    std::printf("static list size: %zu\n", shared_list().size());

    Derived d;
    const Base& as_base = d;
    std::printf("through Derived&: %s\n", d.greet().c_str());
    std::printf("through Base&:    %s\n", as_base.greet().c_str());   // 调的是 Derived 的函数，默认参数却是 Base 的

    std::printf("double -> Meters implicitly? %d   double -> SafeMeters implicitly? %d\n",
                (int)std::is_convertible_v<double, Meters>, (int)std::is_convertible_v<double, SafeMeters>);
    int status = send_order();                                         // 接住返回值，不然 [[nodiscard]] 会警告
    std::printf("send_order status: %d\n", status);
    std::printf("classify(0)=%d classify(1)=%d classify(7)=%d\n", classify(0), classify(1), classify(7));
    return 0;
}
