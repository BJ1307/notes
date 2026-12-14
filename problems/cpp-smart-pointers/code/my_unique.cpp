// 第 64 题拓展：自己写一个最小的 unique_ptr，看清它“只能移动、离开作用域就释放”是怎么实现的
#include <cstdio>
#include <utility>

template <class T>
class MyUnique {
public:
    explicit MyUnique(T* p = nullptr) : p_(p) {}                  // 接管一个裸指针
    ~MyUnique() { delete p_; }                                      // 离开作用域：释放（delete nullptr 什么也不做）

    MyUnique(const MyUnique&) = delete;                             // 禁止复制：否则两个对象会各 delete 一次
    MyUnique& operator=(const MyUnique&) = delete;

    MyUnique(MyUnique&& other) noexcept : p_(other.p_) { other.p_ = nullptr; }   // 移动构造：把指针拿过来，原来的置空
    MyUnique& operator=(MyUnique&& other) noexcept {                // 移动赋值
        if (this != &other) {
            delete p_;                                              // 先释放自己原来拥有的
            p_ = other.p_;
            other.p_ = nullptr;
        }
        return *this;
    }

    T* operator->() const { return p_; }                            // 让 u->id 这样的写法可用
    T& operator*() const { return *p_; }
    explicit operator bool() const { return p_ != nullptr; }       // if (u) 判断是否为空
    T* get() const { return p_; }

private:
    T* p_;
};

struct Order {
    long id;
    explicit Order(long i) : id(i) { std::printf("  + Order %ld 构造\n", id); }
    ~Order() { std::printf("  - Order %ld 析构\n", id); }
};

int main() {
    std::printf("[1] 离开作用域自动释放：\n");
    { MyUnique<Order> a(new Order(1)); }
    std::printf("[2] 移动：\n");
    MyUnique<Order> b(new Order(2));
    MyUnique<Order> c(std::move(b));
    std::printf("  b %s，c 指向 Order %ld\n", b ? "非空" : "是空的", c->id);
    std::printf("[3] 移动赋值会先释放自己原来的对象：\n");
    MyUnique<Order> d(new Order(3));
    d = std::move(c);
    std::printf("  d 指向 Order %ld，c %s\n", d->id, c ? "非空" : "是空的");
    std::printf("[4] sizeof(MyUnique<Order>) = %zu\n", sizeof(MyUnique<Order>));
    std::printf("[5] main 结束：\n");
    return 0;
}
