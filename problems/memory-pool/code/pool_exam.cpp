// 考场版：固定大小对象的内存池。空格子用存在格子里的指针串成链表，分配取头、释放挂回头，O(1)。
#include <cstddef>
#include <cstdio>
#include <memory>
#include <new>
#include <utility>
#include <vector>

template <class T, std::size_t N = 4096>
class Pool {
    union Slot {                                              // 空着时存“下一个空格子”，用着时存 T
        Slot* next;
        alignas(T) unsigned char buf[sizeof(T)];
    };
    std::vector<std::unique_ptr<Slot[]>> chunks;              // 向系统要来的大块，池子析构时自动归还
    Slot* head = nullptr;                                     // 空闲链表的头
    void grow() {
        chunks.emplace_back(new Slot[N]);
        Slot* c = chunks.back().get();
        for (std::size_t i = 0; i + 1 < N; ++i) c[i].next = &c[i + 1];   // 新块里的格子依次串起来
        c[N - 1].next = head;                                 // 尾巴接上原来的链表
        head = c;
    }

public:
    template <class... A>
    T* create(A&&... a) {
        if (!head) grow();
        Slot* s = head;
        head = s->next;                                       // 取链表头
        return new (s->buf) T(std::forward<A>(a)...);         // placement new：在这块内存上构造
    }
    void destroy(T* p) {
        p->~T();                                              // 显式调用析构函数
        Slot* s = reinterpret_cast<Slot*>(p);
        s->next = head;                                       // 挂回链表头
        head = s;
    }
};

struct Order {
    long id;
    double px;
    int qty;
    Order(long i, double p, int q) : id(i), px(p), qty(q) {}
};

int main() {
    Pool<Order, 4> pool;                                      // 每块 4 个格子，便于观察扩容
    Order* a = pool.create(1, 100.5, 10);
    Order* b = pool.create(2, 100.25, 20);
    Order* c = pool.create(3, 100.0, 30);
    const auto gap = reinterpret_cast<char*>(b) - reinterpret_cast<char*>(a);
    std::printf("sizeof(Order) = %zu，相邻两个格子相差 %td 字节\n", sizeof(Order), gap);
    pool.destroy(b);
    Order* d = pool.create(4, 99.75, 40);
    std::printf("释放 b 后再分配，d 用的正是 b 的格子：%s\n", d == b ? "是" : "否");
    Order* e = pool.create(5, 99.5, 50);
    Order* f = pool.create(6, 99.25, 60);                    // 第 5 个格子：第一块用完，要了新的一块
    const auto off = reinterpret_cast<char*>(f) - reinterpret_cast<char*>(a);
    std::printf("e 是第一块的最后一个格子：%s；f 来自新的一块（不在第一块的范围里）：%s\n",
                reinterpret_cast<char*>(e) - reinterpret_cast<char*>(a) == 3 * gap ? "是" : "否",
                off < 0 || off >= 4 * gap ? "是" : "否");
    std::printf("对象的内容没有被打扰：a %ld %.2f %d，c %ld，d %ld，e %ld，f %ld\n", a->id, a->px, a->qty, c->id, d->id, e->id, f->id);
    for (Order* p : {a, c, d, e, f}) pool.destroy(p);
    return 0;
}
