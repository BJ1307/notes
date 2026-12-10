// 第 31 题：生产者通过消息同步键值表，消息乱序、重复到达（C++ 版，和 kvstore.py 一致）。
// 输入：
//   put k v / del k        生产者的一次操作（产生一条消息，序列号从 1 开始依次加 1）
//   deliver i j k ...      按这个顺序把第 i、j、k… 号消息送给消费者（可以重复、可以乱序）
//   get k                  查询消费者，输出值或 (none)
//   gc                     清理墓碑，输出清理了几个
//   threads T seed         多线程测试：T 个线程同时把全部消息（打乱、各送两遍）送给同一个消费者，
//                          输出消费者的最终状态是否和生产者一致
//   dump                   按键排序输出消费者的全部内容
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
using namespace std;

enum class Op : uint8_t { Put, Del };

// 消息：键、全局序列号、操作、值（删除时为空）
struct Message {
    string key;
    uint64_t seq;
    Op op;
    string value;
};

// 生产者：权威的表 + 递增的序列号
class Producer {
public:
    Message put(const string& k, const string& v) {
        state_[k] = v;
        return emit(k, Op::Put, v);                       // 插入和更新：带完整新值
    }
    Message del(const string& k) {
        state_.erase(k);
        return emit(k, Op::Del, "");                      // 删除也是一条带序列号的消息
    }
    const map<string, string>& state() const { return state_; }
    const vector<Message>& log() const { return log_; }
private:
    Message emit(const string& k, Op op, const string& v) {
        log_.push_back(Message{k, ++seq_, op, v});        // 先加 1 再用：序列号从 1 开始、严格递增
        return log_.back();
    }
    uint64_t seq_ = 0;
    map<string, string> state_;
    vector<Message> log_;
};

// 消费者：每个键只保留序列号最大的消息的结果；删除留下墓碑。线程安全：写用独占锁，读用共享锁。
class Consumer {
public:
    bool on_message(const Message& m) {
        unique_lock<shared_mutex> lock(mu_);              // 写操作：同一时刻只允许一个线程改
        track(m.seq);
        auto it = map_.find(m.key);
        if (it != map_.end() && it->second.seq >= m.seq) return false;   // 旧消息或重复：丢掉
        if (it == map_.end() && m.seq <= gc_floor_) return false;        // 墓碑已清理，比清理线老的只能是重复
        map_[m.key] = Entry{m.seq, m.op == Op::Put, m.value};            // 删除写成墓碑
        return true;
    }
    optional<string> get(const string& k) const {
        shared_lock<shared_mutex> lock(mu_);              // 读操作：多个线程可以同时读
        auto it = map_.find(k);
        if (it == map_.end() || !it->second.alive) return nullopt;       // 没有或已删除
        return it->second.value;
    }
    size_t gc() {                                         // 清理序列号 ≤ 水位线的墓碑
        unique_lock<shared_mutex> lock(mu_);
        size_t n = 0;
        for (auto it = map_.begin(); it != map_.end();) {
            if (!it->second.alive && it->second.seq <= watermark_) { it = map_.erase(it); ++n; }
            else ++it;
        }
        gc_floor_ = watermark_;
        return n;
    }
    map<string, string> snapshot() const {
        shared_lock<shared_mutex> lock(mu_);
        map<string, string> out;
        for (auto& [k, e] : map_) if (e.alive) out[k] = e.value;
        return out;
    }
private:
    struct Entry { uint64_t seq; bool alive; string value; };
    void track(uint64_t s) {                              // 维护"1..watermark 全部收到"
        if (s <= watermark_) return;
        above_.insert(s);
        while (!above_.empty() && *above_.begin() == watermark_ + 1) {
            above_.erase(above_.begin());
            ++watermark_;
        }
    }
    unordered_map<string, Entry> map_;
    set<uint64_t> above_;                                 // 收到了但还不连续的序列号
    uint64_t watermark_ = 0, gc_floor_ = 0;
    mutable shared_mutex mu_;
};

int main() {
    Producer prod;
    Consumer cons;
    string line;
    while (getline(cin, line)) {
        istringstream in(line);
        string cmd;
        if (!(in >> cmd)) continue;
        if (cmd == "put") { string k, v; in >> k >> v; prod.put(k, v); }
        else if (cmd == "del") { string k; in >> k; prod.del(k); }
        else if (cmd == "deliver") {
            size_t i; string flags;
            while (in >> i) flags += cons.on_message(prod.log()[i - 1]) ? '1' : '0';   // 1 = 应用，0 = 丢掉
            cout << flags << "\n";
        } else if (cmd == "get") {
            string k; in >> k;
            auto v = cons.get(k);
            cout << (v ? *v : "(none)") << "\n";
        } else if (cmd == "gc") {
            cout << cons.gc() << "\n";
        } else if (cmd == "dump") {
            for (auto& [k, v] : cons.snapshot()) cout << k << "=" << v << " ";
            cout << "\n";
        } else if (cmd == "threads") {
            int T; unsigned seed; in >> T >> seed;
            Consumer c2;                                      // 新的消费者
            vector<const Message*> all;
            for (auto& m : prod.log()) { all.push_back(&m); all.push_back(&m); }   // 每条消息送两遍
            mt19937 rng(seed);
            shuffle(all.begin(), all.end(), rng);             // 完全打乱顺序
            vector<thread> pool;
            for (int t = 0; t < T; ++t)                       // T 个线程同时投递，各负责一段
                pool.emplace_back([&, t] {
                    for (size_t i = t; i < all.size(); i += T) c2.on_message(*all[i]);
                });
            for (auto& th : pool) th.join();
            cout << (c2.snapshot() == prod.state() ? "same" : "different") << "\n";
        }
    }
    return 0;
}
