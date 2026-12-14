// 第 81 题（上）：这一行调用的是哪个构造函数？（C++17）
// Tracer 在每个特殊成员函数里打印一行，于是每个场景到底发生了什么一目了然。
// 用法：./ctors            依次运行所有场景，每个场景先打印 "== 名字"，再打印发生的调用
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

struct Tracer {
    int id;
    static inline int next_id = 0;                      // inline 静态成员（C++17）：类里直接定义，不用在 .cpp 里再写一遍

    Tracer() : id(++next_id) { std::printf("  default   #%d\n", id); }
    explicit Tracer(int v) : id(++next_id) { std::printf("  from int  #%d (v=%d)\n", id, v); }   // explicit：不允许 Tracer t = 5;
    Tracer(const Tracer& o) : id(++next_id) { std::printf("  copy      #%d <- #%d\n", id, o.id); }
    Tracer(Tracer&& o) noexcept : id(++next_id) { std::printf("  move      #%d <- #%d\n", id, o.id); }
    Tracer& operator=(const Tracer& o) { std::printf("  copy=     #%d <- #%d\n", id, o.id); return *this; }
    Tracer& operator=(Tracer&& o) noexcept { std::printf("  move=     #%d <- #%d\n", id, o.id); return *this; }
    ~Tracer() { std::printf("  destroy   #%d\n", id); }
};

// 移动构造没有标 noexcept 的版本：vector 扩容时为了"强异常安全"只能拷贝，不敢移动
struct NoNoexcept {
    int id;
    static inline int next_id = 0;
    NoNoexcept() : id(++next_id) {}
    NoNoexcept(const NoNoexcept& o) : id(++next_id) { std::printf("  copy      #%d <- #%d\n", id, o.id); }
    NoNoexcept(NoNoexcept&& o) : id(++next_id) { std::printf("  move      #%d <- #%d\n", id, o.id); }   // 没有 noexcept
};

Tracer make_prvalue() { return Tracer{}; }               // 返回纯右值：C++17 保证不拷贝、不移动
Tracer make_named() {
    Tracer t;                                           // 返回具名局部变量：NRVO 通常省掉，省不掉时用移动
    return t;
}
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpessimizing-move"
Tracer make_moved() {
    Tracer t;
    return std::move(t);                                // 画蛇添足：禁止了 NRVO，反而多一次移动
}
#pragma GCC diagnostic pop
void take_by_value(Tracer t) { std::printf("  (in take_by_value, got #%d)\n", t.id); }
void take_by_ref(const Tracer& t) { std::printf("  (in take_by_ref, got #%d)\n", t.id); }

void sink(Tracer&& t) {                                  // t 的类型是右值引用，但 t 有名字，表达式 t 是左值
    Tracer u = t;                                       // 拷贝
    Tracer w = std::move(t);                            // 要移动必须再写一次 std::move
}

struct Legacy {                                         // 用户写了析构函数：编译器不再生成移动构造
    Tracer t;
    ~Legacy() {}
};

struct ByValue {                                        // 按值接收，再 move 进成员
    Tracer t;
    explicit ByValue(Tracer x) : t(std::move(x)) {}
};
struct ByConstRef {                                     // 按常量引用接收，再拷贝进成员
    Tracer t;
    explicit ByConstRef(const Tracer& x) : t(x) {}
};
struct TwoOverloads {                                   // 左值、右值各写一个重载
    Tracer t;
    explicit TwoOverloads(const Tracer& x) : t(x) {}
    explicit TwoOverloads(Tracer&& x) : t(std::move(x)) {}
};

#define SCENE(name) std::printf("== %s\n", name);

int main() {
    {
        SCENE("Tracer a;")
        Tracer a;
        SCENE("Tracer b = a;  (copy-init from lvalue)")
        Tracer b = a;
        SCENE("Tracer c(a);  /  Tracer d{a};")
        Tracer c(a);
        Tracer d{a};
        SCENE("Tracer e = std::move(a);")
        Tracer e = std::move(a);
        SCENE("b = c;  (already exists: assignment, not construction)")
        b = c;
        SCENE("b = std::move(c);")
        b = std::move(c);
        SCENE("b = Tracer{};  (temporary, then move-assign, then destroy temp)")
        b = Tracer{};
        SCENE("const Tracer k; Tracer m = std::move(k);  (const: move falls back to copy)")
        const Tracer k;
        Tracer m = std::move(k);
        SCENE("Tracer x{7};  (explicit int ctor; Tracer x = 7; would not compile)")
        Tracer x{7};
        SCENE("end of block: destroyed in reverse order of construction")
    }
    {
        SCENE("Tracer p = make_prvalue();  (guaranteed elision: one object)")
        Tracer p = make_prvalue();
        SCENE("Tracer q = make_named();  (NRVO)")
        Tracer q = make_named();
        SCENE("Tracer r = make_moved();  (return std::move(local): extra move)")
        Tracer r = make_moved();
        SCENE("auto s = Tracer{};  (C++17: no temporary, no move)")
        auto s = Tracer{};
        SCENE("take_by_value(p);  (copy into parameter)")
        take_by_value(p);
        SCENE("take_by_value(std::move(p));  (move into parameter)")
        take_by_value(std::move(p));
        SCENE("take_by_value(Tracer{});  (prvalue initializes the parameter directly)")
        take_by_value(Tracer{});
        SCENE("take_by_ref(q);  (no object created)")
        take_by_ref(q);
        SCENE("end of block")
    }
    {
        std::vector<Tracer> v;
        v.reserve(4);                                    // 先留好空间，避免扩容干扰
        SCENE("v.push_back(Tracer{});  (construct temp, move into vector, destroy temp)")
        v.push_back(Tracer{});
        SCENE("v.emplace_back();  (construct in place)")
        v.emplace_back();
        SCENE("v.emplace_back(5);  (forwards 5 to the int ctor, in place)")
        v.emplace_back(5);
        SCENE("Tracer w;")
        Tracer w;
        SCENE("v.push_back(w);  (copy)")
        v.push_back(w);
        SCENE("v.push_back(Tracer{}) when full: reallocation moves old elements (move is noexcept)")
        v.push_back(Tracer{});
        SCENE("end of block")
    }
    {
        std::vector<NoNoexcept> u(2);
        SCENE("vector growth when move ctor is NOT noexcept: old elements are copied")
        u.emplace_back();
        SCENE("end of block (NoNoexcept has a silent destructor)")
    }
    {
        SCENE("std::vector<int> v1(3, 1);  vs  std::vector<int> v2{3, 1};")
        std::vector<int> v1(3, 1);
        std::vector<int> v2{3, 1};
        std::printf("  v1.size()=%zu  v2.size()=%zu  (braces prefer the initializer_list ctor)\n", v1.size(), v2.size());
        SCENE("std::string s1(3, 'a');  vs  std::string s2{3, 'a'};")
        std::string s1(3, 'a');
        std::string s2{3, 'a'};
        std::printf("  s1=\"%s\" (size %zu)  s2 size %zu (chars 3 and 'a')\n", s1.c_str(), s1.size(), s2.size());
    }
    {
        SCENE("sink(Tracer{});  (named rvalue reference is an lvalue)")
        sink(Tracer{});
        SCENE("Legacy a2; Legacy b2 = std::move(a2);  (user-declared destructor: no implicit move)")
        Legacy a2;
        Legacy b2 = std::move(a2);
        SCENE("end of block")
    }
    {
        SCENE("Tracer w;  (an lvalue to pass in)")
        Tracer w;
        SCENE("ByValue h1(w);")
        ByValue h1(w);
        SCENE("ByValue h2(Tracer{});")
        ByValue h2(Tracer{});
        SCENE("ByConstRef h3(w);")
        ByConstRef h3(w);
        SCENE("ByConstRef h4(Tracer{});")
        ByConstRef h4(Tracer{});
        SCENE("TwoOverloads h5(w);")
        TwoOverloads h5(w);
        SCENE("TwoOverloads h6(Tracer{});")
        TwoOverloads h6(Tracer{});
        SCENE("end of block")
    }
    return 0;
}
