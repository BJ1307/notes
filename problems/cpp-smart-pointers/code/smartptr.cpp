// 第 64 题：C++ 智能指针，动手试一遍（C++17，只用标准库）。
// 用法（stdin 一个词）：
//   unique    unique_ptr：独占、只能移动、离开作用域自动释放；大小和自定义删除器
//   shared    shared_ptr：引用计数怎么变；make_shared 少一次内存分配
//   cycle     两个对象用 shared_ptr 互相指着 → 永远不释放；把一边换成 weak_ptr 就好了
//   snapshot  交易里常见的用法：配置的只读快照，读的人拿一份 shared_ptr<const Config>，写的人发布新版本
//   self      enable_shared_from_this：对象要把"指向自己的 shared_ptr"交给别人时怎么做
//   bench     传 shared_ptr 的代价：按值传（每次加减原子计数） vs 按常量引用 vs 裸指针
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

// ---------- 统计堆分配次数：替换全局的 operator new / delete ----------
static std::atomic<long> g_allocs{0};
void* operator new(std::size_t n) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

// ---------- 一个会"报到"的对象：构造和析构时打印，方便看清生命周期 ----------
static int g_live = 0;   // 当前活着的 Order 个数
struct Order {
    long id;
    double px;
    explicit Order(long i, double p = 100.0) : id(i), px(p) { ++g_live; std::printf("  + Order %ld 构造（活着 %d 个）\n", id, g_live); }
    ~Order() { --g_live; std::printf("  - Order %ld 析构（活着 %d 个）\n", id, g_live); }
};

// 接收 unique_ptr 的函数：参数按值接收，意味着调用方必须把所有权"交出来"（std::move）
void take_ownership(std::unique_ptr<Order> o) {
    std::printf("  take_ownership 拿到了 Order %ld，函数结束时它会被释放\n", o->id);
}

void demo_unique() {
    std::printf("[1] make_unique 创建，离开作用域自动析构：\n");
    {
        auto a = std::make_unique<Order>(1);
        std::printf("  a 指向 Order %ld；sizeof(unique_ptr<Order>) = %zu，和裸指针 %zu 一样大\n", a->id,
                    sizeof(a), sizeof(Order*));
    }   // ← 这里 a 离开作用域，Order 1 自动析构
    std::printf("[2] 不能复制，只能移动（移动后原来的指针变成空）：\n");
    auto b = std::make_unique<Order>(2);
    // auto c = b;                 // 编译错误：unique_ptr 的复制构造被删除了
    auto c = std::move(b);         // 所有权从 b 转到 c
    std::printf("  移动后 b %s，c 指向 Order %ld\n", b ? "非空" : "是空的", c->id);
    take_ownership(std::move(c));  // 再把所有权交给函数
    std::printf("  函数返回后 c %s\n", c ? "非空" : "是空的");
    std::printf("[3] 放进容器：容器拥有这些对象，clear() 时全部析构\n");
    {
        std::vector<std::unique_ptr<Order>> book;
        for (long i = 10; i < 13; ++i) book.push_back(std::make_unique<Order>(i));
        book.erase(book.begin());  // 删掉第一个：Order 10 立即析构
        std::printf("  erase 之后还剩 %zu 个，接下来 clear()：\n", book.size());
        book.clear();
    }
    std::printf("[4] 自定义删除器：释放时做别的事（例如把对象还给内存池、关闭文件）\n");
    {
        auto back_to_pool = [](Order* o) { std::printf("  删除器：把 Order %ld 还给内存池\n", o->id); delete o; };
        std::unique_ptr<Order, decltype(back_to_pool)> p(new Order(20), back_to_pool);
        std::printf("  无状态 lambda 删除器：sizeof = %zu；函数指针删除器：sizeof = %zu\n", sizeof(p),
                    sizeof(std::unique_ptr<Order, void (*)(Order*)>));
    }
}

void show_count(const char* what, const std::shared_ptr<Order>& p) {
    std::printf("  %s：use_count = %ld\n", what, p.use_count());
}

void by_value(std::shared_ptr<Order> p) { show_count("按值传进函数（多了一份）", p); }
void by_cref(const std::shared_ptr<Order>& p) { show_count("按常量引用传进函数（不变）", p); }

void demo_shared() {
    std::printf("[1] 引用计数怎么变：\n");
    auto a = std::make_shared<Order>(1);
    show_count("make_shared 之后", a);
    {
        auto b = a;                                  // 复制：计数 +1
        show_count("复制一份 b = a", a);
        std::vector<std::shared_ptr<Order>> watchers(3, a);   // 再复制 3 份
        show_count("再放进 3 个位置", a);
    }                                                // b 和 watchers 离开作用域：计数 −4
    show_count("离开作用域之后", a);
    by_value(a);
    by_cref(a);
    std::printf("  a.reset()：最后一个拥有者放手，对象析构\n");
    a.reset();
    std::printf("[2] 内存分配次数：\n");
    long before = g_allocs.load();
    { auto p = std::shared_ptr<Order>(new Order(2)); }   // 一次给 Order，一次给控制块
    long two = g_allocs.load() - before;
    before = g_allocs.load();
    { auto p = std::make_shared<Order>(3); }             // 对象和控制块放在一起，只分配一次
    long one = g_allocs.load() - before;
    std::printf("  shared_ptr<Order>(new Order)：%ld 次分配；make_shared：%ld 次分配\n", two, one);
    std::printf("  sizeof(shared_ptr<Order>) = %zu（一个指向对象，一个指向控制块）\n", sizeof(std::shared_ptr<Order>));
}

// ---------- 循环引用 ----------
struct NodeStrong {
    std::string name;
    std::shared_ptr<NodeStrong> other;     // 强引用
    explicit NodeStrong(std::string n) : name(std::move(n)) { ++g_live; }
    ~NodeStrong() { --g_live; std::printf("  - %s 析构\n", name.c_str()); }
};
struct Strategy;
struct Book {
    std::vector<std::weak_ptr<Strategy>> listeners;   // 订单簿只"观察"策略，不拥有
    Book() { ++g_live; }
    ~Book() { --g_live; std::printf("  - Book 析构\n"); }
};
struct Strategy {
    std::shared_ptr<Book> book;                       // 策略拥有它用的订单簿
    Strategy() { ++g_live; }
    ~Strategy() { --g_live; std::printf("  - Strategy 析构\n"); }
};

void demo_cycle() {
    std::printf("[1] 互相用 shared_ptr 指着：\n");
    g_live = 0;
    {
        auto a = std::make_shared<NodeStrong>("A");
        auto b = std::make_shared<NodeStrong>("B");
        a->other = b;
        b->other = a;
        std::printf("  a.use_count = %ld, b.use_count = %ld\n", a.use_count(), b.use_count());
    }   // a、b 两个局部变量没了，但 A、B 互相持有，计数都还是 1
    std::printf("  离开作用域后还活着 %d 个对象：内存泄漏，析构函数永远不会被调用\n", g_live);
    std::printf("[2] 一边改成 weak_ptr（只观察、不增加计数）：\n");
    g_live = 0;
    std::weak_ptr<Strategy> spy;
    {
        auto book = std::make_shared<Book>();
        auto strat = std::make_shared<Strategy>();
        strat->book = book;                    // 强引用：Strategy → Book
        book->listeners.push_back(strat);      // 弱引用：Book → Strategy
        spy = strat;
        std::printf("  strat.use_count = %ld（弱引用不算），book.use_count = %ld\n", strat.use_count(), book.use_count());
        if (auto s = book->listeners[0].lock()) std::printf("  lock() 成功：Strategy 还活着，临时多一个拥有者 use_count = %ld\n", s.use_count());
    }
    std::printf("  离开作用域后还活着 %d 个对象；spy.expired() = %s，lock() 得到 %s\n", g_live, spy.expired() ? "true" : "false",
                spy.lock() ? "非空" : "空指针");
}

// ---------- 只读快照：读多写少的配置 ----------
static bool g_quiet = false;   // 压力测试时关掉打印
struct Config {
    int version;
    double max_pos;
    explicit Config(int v) : version(v), max_pos(8.0 - v % 3) { if (!g_quiet) std::printf("  + Config v%d 构造\n", version); }
    ~Config() { if (!g_quiet) std::printf("  - Config v%d 析构\n", version); }
};

void demo_snapshot() {
    std::shared_ptr<const Config> current = std::make_shared<const Config>(1);
    auto load = [&current] { return std::atomic_load(&current); };   // 读：原子地拿一份快照
    auto publish = [&current](std::shared_ptr<const Config> c) { std::atomic_store(&current, std::move(c)); };
    std::printf("[1] 交易线程拿到 v1 的快照，正在用它：\n");
    auto in_use = load();
    std::printf("  交易线程看到 version %d，max_pos %.0f\n", in_use->version, in_use->max_pos);
    std::printf("[2] 风控同事发布 v2（写的人只替换指针，不改旧对象）：\n");
    publish(std::make_shared<const Config>(2));
    std::printf("  新来的读者看到 version %d；交易线程手里的仍是 version %d（不会读到一半新一半旧）\n", load()->version,
                in_use->version);
    std::printf("[3] 交易线程用完放手，v1 才析构：\n");
    in_use.reset();
    std::printf("[4] 一个线程不停地读，另一个线程连续发布 20000 个新版本：\n");
    std::atomic<bool> stop{false};
    std::atomic<long> reads{0}, torn{0};
    std::thread reader([&] {
        while (!stop.load()) {
            auto c = load();
            if (c->max_pos != 8.0 - c->version % 3) torn.fetch_add(1);   // 内容和版本号必须匹配：读到的是完整的一个版本
            reads.fetch_add(1);
        }
    });
    g_quiet = true;                                   // 下面这些版本的构造、析构不打印
    while (reads.load() == 0) std::this_thread::yield();   // 等读者开始读
    for (int v = 3; v <= 20002; ++v) publish(std::make_shared<const Config>(v));
    stop.store(true);
    reader.join();
    std::printf("  发布了 20000 个版本，读者同时读了%s；读到的快照里内容和版本号对不上的次数：%ld\n",
                reads.load() > 1000 ? "上千次" : "若干次", torn.load());
    g_quiet = false;
    std::printf("  函数结束：最后一个版本 v%d 随 current 一起释放\n", load()->version);
}

// ---------- enable_shared_from_this ----------
struct Session : std::enable_shared_from_this<Session> {
    std::shared_ptr<Session> handle() { return shared_from_this(); }   // 和已有的拥有者共享同一个控制块
};

void demo_self() {
    auto s = std::make_shared<Session>();
    auto h = s->handle();
    std::printf("  shared_from_this() 之后 use_count = %ld（同一个控制块，计数 +1）\n", s.use_count());
    std::printf("  错误写法 std::shared_ptr<Session>(this) 会新建第二个控制块，两个计数各自归零时各 delete 一次：重复释放\n");
    Session raw_owned;   // 不是由 shared_ptr 管理的对象
    try {
        auto bad = raw_owned.handle();
        (void)bad;
    } catch (const std::bad_weak_ptr&) {
        std::printf("  对不归 shared_ptr 管理的对象调用 shared_from_this()：抛出 std::bad_weak_ptr（C++17 起）\n");
    }
}

// ---------- 代价 ----------
__attribute__((noinline)) double use_value(std::shared_ptr<Order> p) { return p->px; }
__attribute__((noinline)) double use_cref(const std::shared_ptr<Order>& p) { return p->px; }
__attribute__((noinline)) double use_raw(const Order* p) { return p->px; }

template <class F>
double ns_per_call(F f, long n) {
    const auto t0 = std::chrono::steady_clock::now();
    double s = 0;
    for (long i = 0; i < n; ++i) s += f();
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / static_cast<double>(n);
    if (s < 0) std::printf("%f", s);   // 用一下结果，防止整个循环被优化掉
    return ns;
}

void demo_bench() {
    std::printf("[1] 单线程，每次调用的时间（纳秒）：\n");
    auto p = std::make_shared<Order>(1);
    const long n = 20'000'000;
    const double v = ns_per_call([&] { return use_value(p); }, n);
    const double r = ns_per_call([&] { return use_cref(p); }, n);
    const double w = ns_per_call([&] { return use_raw(p.get()); }, n);
    std::printf("  按值传 shared_ptr %.2f ns；按常量引用 %.2f ns；裸指针 %.2f ns\n", v, r, w);
    std::printf("[2] 两个线程同时按值复制同一个 shared_ptr（引用计数在同一条缓存行上来回争抢）：\n");
    double per[2] = {0, 0};
    std::vector<std::thread> ts;
    for (int k = 0; k < 2; ++k) ts.emplace_back([&, k] { per[k] = ns_per_call([&] { return use_value(p); }, n / 2); });
    for (auto& t : ts) t.join();
    std::printf("  每次调用 %.2f ns 和 %.2f ns（单线程是 %.2f ns）\n", per[0], per[1], v);
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "unique") demo_unique();
    else if (mode == "shared") demo_shared();
    else if (mode == "cycle") demo_cycle();
    else if (mode == "snapshot") demo_snapshot();
    else if (mode == "self") demo_self();
    else if (mode == "bench") demo_bench();
    std::fflush(stdout);
    return 0;
}
