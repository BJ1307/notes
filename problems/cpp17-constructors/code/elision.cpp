// 拓展：保证的复制省略。用 -fno-elide-constructors 关掉"可选的"省略，
// 对比 C++14 和 C++17：C++17 里纯右值初始化同类型对象不是"省略"，而是根本没有临时对象，关不掉。
#include <cstdio>
#include <utility>

struct T {
    int id;
    static int next_id;
    T() : id(++next_id) { std::printf("  default #%d\n", id); }
    T(const T& o) : id(++next_id) { std::printf("  copy    #%d <- #%d\n", id, o.id); }
    T(T&& o) noexcept : id(++next_id) { std::printf("  move    #%d <- #%d\n", id, o.id); }
    ~T() { std::printf("  destroy #%d\n", id); }
};
int T::next_id = 0;

T make_prvalue() { return T{}; }        // 返回纯右值
T make_named() {
    T t;
    return t;                            // 返回具名局部变量（NRVO 是可选的省略）
}

int main() {
    {
        std::printf("== T a = T{};\n");
        T a = T{};
        std::printf("== T b = make_prvalue();\n");
        T b = make_prvalue();
        std::printf("== T c = make_named();\n");
        T c = make_named();
        std::printf("== end of block\n");
    }
    return 0;
}
