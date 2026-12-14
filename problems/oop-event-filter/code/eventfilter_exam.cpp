// 考场版：看到 n 个价格不低于 th 的订单之后，输出接下来 k 个买单。
// 结构：规则的基类 Filter、输出的基类 Sink（生产子类、测试子类），引擎 process 只依赖基类。
// 输入：第一行 th n k repeat；之后每行一个订单 id sym side px qty。输出：被选中的订单号，每行一个。
#include <iostream>
#include <string>
#include <vector>
using namespace std;

struct Order {
    long id;
    string sym;
    char side;
    double px;
    long qty;
};

class Filter {                                       // 规则的接口
public:
    virtual ~Filter() = default;
    virtual bool onOrder(const Order& o) = 0;        // 返回 true：输出这个订单
};

class CountThenTake : public Filter {
    double th;
    int n, k, seen = 0, taken = 0;
    bool repeat;

public:
    CountThenTake(double th, int n, int k, bool repeat) : th(th), n(n), k(k), repeat(repeat) {}
    bool onOrder(const Order& o) override {
        if (seen < n) {                              // 第一阶段：数价格不低于 th 的订单
            if (o.px >= th) ++seen;
            return false;                            // 触发者自己不输出
        }
        if (taken < k and o.side == 'B') {           // 第二阶段：取接下来的买单
            ++taken;
            if (taken == k and repeat) seen = taken = 0;   // 循环模式：从头再数
            return true;
        }
        return false;
    }
};

class Sink {                                         // 输出的接口
public:
    virtual ~Sink() = default;
    virtual void emit(const Order& o) = 0;
};

class PrintSink : public Sink {                      // 生产：发出去（这里打印）
public:
    void emit(const Order& o) override { cout << o.id << "\n"; }
};

class TestSink : public Sink {                       // 测试：记下来，再断言
public:
    vector<long> ids;
    void emit(const Order& o) override { ids.push_back(o.id); }
};

void process(const vector<Order>& orders, Filter& f, Sink& s) {   // 引擎：只认基类
    for (const auto& o : orders)
        if (f.onOrder(o)) s.emit(o);
}

int main() {
    double th;
    int n, k, repeat;
    cin >> th >> n >> k >> repeat;
    vector<Order> orders;
    Order o;
    while (cin >> o.id >> o.sym >> o.side >> o.px >> o.qty) orders.push_back(o);

    CountThenTake rule(th, n, k, repeat != 0);
    PrintSink live;
    process(orders, rule, live);
}
