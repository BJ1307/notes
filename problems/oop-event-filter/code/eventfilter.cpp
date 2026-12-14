// 第 83 题：OOP 的事件过滤（C++17，只用标准库）。
// "看到 5 个成交价 ≥ 100 的订单之后，输出接下来 3 个买单"——拆成可以组合的小类：
//   Predicate（无状态条件）、Stage（有状态阶段）、OrderSource / OrderSink（输入输出，生产版和测试版各一个子类）。
// 用法：第一行是模式，之后每行一个订单 "id,symbol,side,price,qty,ts"
//   once / repeat / per_symbol    按规则过滤，输出被选中的订单 id
//   bench N                       比较"每个订单查 5 次 map"、"查 1 次"、"预先换成整数编号"的耗时
//   selftest                      用测试版的 VectorSource + RecordingSink 跑手算的例子，检查结果
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

enum class Side : char { Buy = 'B', Sell = 'S' };

struct Order {
    uint64_t id;
    std::string symbol;
    Side side;
    double price;                                      // 成交价
    int64_t qty;
    int64_t ts;
};

// ================= 条件：无状态，可以共享 =================
class Predicate {
public:
    virtual ~Predicate() = default;                    // 有虚函数的基类，析构函数必须是虚的
    virtual bool test(const Order& o) const = 0;       // 纯虚函数：子类必须实现
};
using PredPtr = std::shared_ptr<const Predicate>;      // 条件不可变，多个阶段共享同一个对象

class PriceAtLeast final : public Predicate {
public:
    explicit PriceAtLeast(double px) : px_(px) {}
    bool test(const Order& o) const override { return o.price >= px_; }
private:
    double px_;
};

class SideIs final : public Predicate {
public:
    explicit SideIs(Side s) : s_(s) {}
    bool test(const Order& o) const override { return o.side == s_; }
private:
    Side s_;
};

class AllOf final : public Predicate {
public:
    explicit AllOf(std::vector<PredPtr> ps) : ps_(std::move(ps)) {}
    bool test(const Order& o) const override {
        for (const auto& p : ps_)
            if (!p->test(o)) return false;
        return true;
    }
private:
    std::vector<PredPtr> ps_;
};

// ================= 阶段：有状态 =================
class Stage {
public:
    virtual ~Stage() = default;
    virtual bool on_order(const Order& o) = 0;         // 处理一个订单；返回 true 表示输出它
    virtual bool done() const = 0;                     // 这个阶段完成了吗
    virtual void reset() = 0;                          // 回到初始状态
};

class WaitFor final : public Stage {                   // 只计数、不输出
public:
    WaitFor(PredPtr p, int n) : p_(std::move(p)), n_(n) {}
    bool on_order(const Order& o) override {
        if (count_ < n_ and p_->test(o)) ++count_;
        return false;
    }
    bool done() const override { return count_ >= n_; }
    void reset() override { count_ = 0; }
private:
    PredPtr p_;
    int n_, count_ = 0;
};

class TakeNext final : public Stage {                  // 输出接下来 k 个满足条件的订单
public:
    TakeNext(PredPtr p, int k) : p_(std::move(p)), k_(k) {}
    bool on_order(const Order& o) override {
        if (taken_ < k_ and p_->test(o)) {
            ++taken_;
            return true;
        }
        return false;
    }
    bool done() const override { return taken_ >= k_; }
    void reset() override { taken_ = 0; }
private:
    PredPtr p_;
    int k_, taken_ = 0;
};

class Sequence final : public Stage {                  // 按顺序跑几个阶段
public:
    Sequence(std::vector<std::unique_ptr<Stage>> stages, bool repeat) : stages_(std::move(stages)), repeat_(repeat) {}
    bool on_order(const Order& o) override {
        if (cur_ == stages_.size()) return false;      // 一次性的规则已经跑完
        const bool out = stages_[cur_]->on_order(o);
        if (stages_[cur_]->done()) {
            ++cur_;                                    // 完成当前阶段的订单不再交给下一阶段
            if (cur_ == stages_.size() and repeat_) reset();
        }
        return out;
    }
    bool done() const override { return !repeat_ and cur_ == stages_.size(); }
    void reset() override {
        cur_ = 0;
        for (auto& s : stages_) s->reset();
    }
private:
    std::vector<std::unique_ptr<Stage>> stages_;       // 独占：每个阶段只属于这一个序列
    bool repeat_;
    size_t cur_ = 0;
};

class PerSymbol final : public Stage {                 // 每个代码一份独立的阶段
public:
    explicit PerSymbol(std::function<std::unique_ptr<Stage>()> factory) : factory_(std::move(factory)) {}
    bool on_order(const Order& o) override {
        auto it = by_symbol_.find(o.symbol);           // 只查一次哈希表
        if (it == by_symbol_.end()) it = by_symbol_.emplace(o.symbol, factory_()).first;
        return it->second->on_order(o);                // 之后都通过迭代器访问，不再 find
    }
    bool done() const override { return false; }
    void reset() override { by_symbol_.clear(); }
private:
    std::function<std::unique_ptr<Stage>()> factory_;
    std::unordered_map<std::string, std::unique_ptr<Stage>> by_symbol_;
};

std::unique_ptr<Stage> the_rule(bool repeat, double px = 100.0, int n = 5, int k = 3) {
    std::vector<std::unique_ptr<Stage>> st;
    st.push_back(std::make_unique<WaitFor>(std::make_shared<PriceAtLeast>(px), n));
    st.push_back(std::make_unique<TakeNext>(std::make_shared<SideIs>(Side::Buy), k));
    return std::make_unique<Sequence>(std::move(st), repeat);
}

// ================= 输入、输出：生产版和测试版 =================
class OrderSource {
public:
    virtual ~OrderSource() = default;
    virtual std::optional<Order> next() = 0;           // 没有更多订单时返回空
};

class StreamSource final : public OrderSource {        // 生产：从文本流逐行解析
public:
    explicit StreamSource(std::istream& in) : in_(in) {}
    std::optional<Order> next() override {
        std::string line;
        while (std::getline(in_, line)) {
            if (line.empty()) continue;
            std::istringstream ss(line);
            std::string f[6];
            for (auto& x : f) std::getline(ss, x, ',');
            return Order{std::stoull(f[0]), f[1], static_cast<Side>(f[2][0]), std::stod(f[3]), std::stoll(f[4]), std::stoll(f[5])};
        }
        return std::nullopt;
    }
private:
    std::istream& in_;
};

class VectorSource final : public OrderSource {        // 测试：订单在内存里
public:
    explicit VectorSource(std::vector<Order> v) : v_(std::move(v)) {}
    std::optional<Order> next() override {
        if (i_ == v_.size()) return std::nullopt;
        return v_[i_++];
    }
private:
    std::vector<Order> v_;
    size_t i_ = 0;
};

class OrderSink {
public:
    virtual ~OrderSink() = default;
    virtual void emit(const Order& o) = 0;
};

class PrintSink final : public OrderSink {             // 生产：打印（真实系统里是发消息、下单）
public:
    void emit(const Order& o) override { std::printf(" %llu", static_cast<unsigned long long>(o.id)); }
};

class RecordingSink final : public OrderSink {         // 测试：记下来，方便断言
public:
    void emit(const Order& o) override { ids.push_back(o.id); }
    std::vector<uint64_t> ids;
};

size_t run(OrderSource& src, Stage& stage, OrderSink& sink) {   // 引擎只依赖基类，不知道具体是哪个子类
    size_t n = 0;
    while (auto o = src.next())
        if (stage.on_order(*o)) {
            sink.emit(*o);
            ++n;
        }
    return n;
}

// ================= 查表次数的测速 =================
struct State { int count = 0; int taken = 0; bool armed = false; };

void bench(size_t n) {
    std::vector<std::string> syms;
    for (int i = 0; i < 500; ++i) syms.push_back("SYM" + std::to_string(i));
    std::vector<size_t> pick(n);
    uint64_t s = 42;
    for (auto& p : pick) { s = s * 6364136223846793005ULL + 1442695040888963407ULL; p = (s >> 33) % syms.size(); }
    using clk = std::chrono::steady_clock;
    auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    long check[3] = {0, 0, 0};

    std::unordered_map<std::string, State> m1;
    auto t0 = clk::now();
    for (size_t i = 0; i < n; ++i) {                    // 面试里那种写法：同一个 key 反复 find
        const std::string& k = syms[pick[i]];
        if (m1.find(k) == m1.end()) m1[k] = State{};
        m1.find(k)->second.count++;
        if (m1.find(k)->second.count % 5 == 0) m1.find(k)->second.armed = true;
        check[0] += m1.find(k)->second.armed;
    }
    auto t1 = clk::now();
    std::unordered_map<std::string, State> m2;
    for (size_t i = 0; i < n; ++i) {                    // 查一次，拿到引用以后都用它
        auto [it, inserted] = m2.try_emplace(syms[pick[i]]);
        State& st = it->second;
        st.count++;
        if (st.count % 5 == 0) st.armed = true;
        check[1] += st.armed;
    }
    auto t2 = clk::now();
    std::vector<State> v3(syms.size());                 // 入口处把代码换成整数编号，之后直接下标
    for (size_t i = 0; i < n; ++i) {
        State& st = v3[pick[i]];
        st.count++;
        if (st.count % 5 == 0) st.armed = true;
        check[2] += st.armed;
    }
    auto t3 = clk::now();
    std::printf("same %d ms_find5 %.2f ms_find1 %.2f ms_intid %.2f\n", static_cast<int>(check[0] == check[1] && check[1] == check[2]),
                ms(t1 - t0), ms(t2 - t1), ms(t3 - t2));
}

bool selftest() {                                      // 单元测试：同一个 run()，换上测试用的子类
    const double px[12] = {101, 99, 100, 102, 98, 103, 104, 97, 95, 99, 101, 100};
    const char side[13] = "SBSBBSBBSBBB";
    std::vector<Order> v;
    for (int i = 0; i < 12; ++i) v.push_back({static_cast<uint64_t>(i + 1), "AAPL", static_cast<Side>(side[i]), px[i], 100, 1000 + i});
    VectorSource src(v);
    RecordingSink sink;
    auto rule = the_rule(false);
    run(src, *rule, sink);
    const std::vector<uint64_t> expect{8, 10, 11};
    std::printf("selftest got");
    for (auto id : sink.ids) std::printf(" %llu", static_cast<unsigned long long>(id));
    std::printf(" -> %s\n", sink.ids == expect ? "PASS" : "FAIL");
    return sink.ids == expect;
}

int main() {
    std::string mode;
    std::getline(std::cin, mode);
    std::istringstream ms(mode);
    std::string m;
    ms >> m;
    if (m == "selftest") return selftest() ? 0 : 1;
    if (m == "bench") {
        size_t n;
        ms >> n;
        bench(n);
        return 0;
    }
    StreamSource src(std::cin);
    PrintSink sink;
    std::unique_ptr<Stage> stage;
    if (m == "once") stage = the_rule(false);
    else if (m == "repeat") stage = the_rule(true);
    else stage = std::make_unique<PerSymbol>([] { return the_rule(true); });
    std::printf("emitted:");
    const size_t n = run(src, *stage, sink);
    std::printf("\ncount %zu\n", n);
    return 0;
}
