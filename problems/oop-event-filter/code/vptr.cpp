// 拓展：虚函数让对象多了一个指针；按值传基类会“切片”，丢掉子类的那一部分。
#include <cstdio>

struct Plain {                       // 没有虚函数
    int x;
    const char* name() const { return "Plain"; }
};

struct Base {                        // 有虚函数：对象里多一个指向虚函数表的指针
    int x = 0;
    virtual ~Base() = default;
    virtual const char* name() const { return "Base"; }
};

struct Derived : Base {
    int y = 0;
    const char* name() const override { return "Derived"; }
};

const char* by_ref(const Base& b) { return b.name(); }    // 引用：动态分派，看对象的真实类型
const char* by_value(Base b) { return b.name(); }         // 按值：只拷贝了 Base 那一部分（切片）

int main() {
    std::printf("sizeof(Plain) %zu\n", sizeof(Plain));
    std::printf("sizeof(Base) %zu\n", sizeof(Base));
    std::printf("sizeof(Derived) %zu\n", sizeof(Derived));
    Derived d;
    std::printf("by_ref %s\n", by_ref(d));
    std::printf("by_value %s\n", by_value(d));
    return 0;
}
