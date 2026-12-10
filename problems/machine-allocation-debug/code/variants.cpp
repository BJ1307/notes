// 第 33 题的各种写法：同一个算法换不同的容器，以及几个常见变体。
// 输入：第一行模式 all / erase_demo；all 模式再读 n 和 n 行 "编号 开始 时长"。
// all 模式每个写法输出一行：名字 机器数 [按输入顺序每个任务的机器编号]

#include <algorithm>
#include <cstdint>
#include <functional>  // std::greater
#include <iostream>
#include <queue>       // std::priority_queue
#include <set>         // std::set, std::multiset
#include <string>
#include <utility>
#include <vector>

using Time = std::int64_t;

struct Job {
    int id;
    Time start, duration;
    Time end() const { return start + duration; }
};

// 按开始时间排好的下标顺序（不改原数组，答案按原顺序输出）
std::vector<int> order_by_start(const std::vector<Job>& jobs) {
    std::vector<int> idx(jobs.size());
    for (std::size_t i = 0; i < jobs.size(); ++i) idx[i] = static_cast<int>(i);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {   // [&]：lambda 按引用用外面的 jobs
        if (jobs[a].start != jobs[b].start) return jobs[a].start < jobs[b].start;
        return a < b;
    });
    return idx;
}

void print(const std::string& name, int count, const std::vector<int>& machine) {
    std::cout << name << ' ' << count;
    for (int m : machine) std::cout << ' ' << m;
    std::cout << '\n';
}

// 1. 逐台扫描：O(n·k)。不需要任何有序容器，最容易写对，面试时可以先写这个保底。
void scan(const std::vector<Job>& jobs) {
    std::vector<Time> free_at;                     // free_at[m]：机器 m 下次空闲的时刻
    std::vector<int> machine(jobs.size());
    for (int i : order_by_start(jobs)) {
        int chosen = -1;
        for (std::size_t m = 0; m < free_at.size(); ++m) {
            if (free_at[m] <= jobs[i].start) { chosen = static_cast<int>(m); break; }
        }
        if (chosen < 0) { chosen = static_cast<int>(free_at.size()); free_at.push_back(0); }
        free_at[chosen] = jobs[i].end();
        machine[i] = chosen;
    }
    print("scan", static_cast<int>(free_at.size()), machine);
}

// 2. set<pair<Time,int>>：pair 自带"先比 first 再比 second"的 <，不用自己写比较器
void set_pair(const std::vector<Job>& jobs) {
    std::set<std::pair<Time, int>> states;         // (下次空闲时间, 机器编号)
    std::vector<int> machine(jobs.size());
    int next_id = 0;
    for (int i : order_by_start(jobs)) {
        int m;
        if (!states.empty() && states.begin()->first <= jobs[i].start) {
            m = states.begin()->second;
            states.erase(states.begin());
        } else {
            m = next_id++;
        }
        states.insert({jobs[i].end(), m});
        machine[i] = m;
    }
    print("set_pair", static_cast<int>(states.size()), machine);
}

// 3. multiset + 只比时间的比较器：允许"等价"元素并存，所以只比时间也不会丢机器
struct State { Time t; int m; };
struct ByTime {                                    // 比较器也可以写成一个"函数对象"
    bool operator()(const State& a, const State& b) const { return a.t < b.t; }
};
void multiset_time_only(const std::vector<Job>& jobs) {
    std::multiset<State, ByTime> states;
    std::vector<int> machine(jobs.size());
    int next_id = 0;
    for (int i : order_by_start(jobs)) {
        int m;
        if (!states.empty() && states.begin()->t <= jobs[i].start) {
            m = states.begin()->m;
            states.erase(states.begin());          // 按迭代器删：只删这一个
        } else {
            m = next_id++;
        }
        states.insert({jobs[i].end(), m});
        machine[i] = m;
    }
    print("multiset_time_only", static_cast<int>(states.size()), machine);
}

// 4. priority_queue 最小堆：只需要"看最小的、弹出最小的、放进去"，堆正好够用
void pq(const std::vector<Job>& jobs) {
    using Item = std::pair<Time, int>;
    // 默认 priority_queue 是最大堆；第三个模板参数换成 greater<> 就变成最小堆
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
    std::vector<int> machine(jobs.size());
    int next_id = 0;
    for (int i : order_by_start(jobs)) {
        int m;
        if (!heap.empty() && heap.top().first <= jobs[i].start) {
            m = heap.top().second;
            heap.pop();
        } else {
            m = next_id++;
        }
        heap.push({jobs[i].end(), m});
        machine[i] = m;
    }
    print("priority_queue", static_cast<int>(heap.size()), machine);
}

// 5. 只存"正在运行的任务"：先把已经结束的都删掉，机器数 = 运行中任务数的最大值
void running_only(const std::vector<Job>& jobs) {
    std::multiset<Time> running;                   // 正在运行的任务的结束时刻
    std::size_t best = 0;
    for (int i : order_by_start(jobs)) {
        while (!running.empty() && *running.begin() <= jobs[i].start) {
            running.erase(running.begin());
        }
        running.insert(jobs[i].end());
        best = std::max(best, running.size());     // 这里必须记最大值：集合会变小
    }
    print("running_only_max_size", static_cast<int>(best), {});
}

// 6. 只要数量：扫描线。结束事件排在开始事件前面（同一时刻先腾出再占用）
void sweep(const std::vector<Job>& jobs) {
    std::vector<std::pair<Time, int>> ev;
    for (const Job& j : jobs) { ev.push_back({j.start, +1}); ev.push_back({j.end(), -1}); }
    std::sort(ev.begin(), ev.end());
    int cur = 0, best = 0;
    for (const auto& e : ev) { cur += e.second; best = std::max(best, cur); }
    print("sweep_count", best, {});
}

// 7. 端点更严格：前一个任务结束时刻必须"严格早于"下一个开始（CSES Room Allocation 的规则）
void strict_endpoint(const std::vector<Job>& jobs) {
    std::set<std::pair<Time, int>> states;
    std::vector<int> machine(jobs.size());
    int next_id = 0;
    for (int i : order_by_start(jobs)) {
        int m;
        if (!states.empty() && states.begin()->first < jobs[i].start) {   // 唯一的改动：<= 变成 <
            m = states.begin()->second;
            states.erase(states.begin());
        } else {
            m = next_id++;
        }
        states.insert({jobs[i].end(), m});
        machine[i] = m;
    }
    print("strict_endpoint", static_cast<int>(states.size()), machine);
}

// 8. 追问：要求总是用"编号最小的空闲机器"。忙的机器放最小堆（按结束时刻），空闲的机器编号放 set
void lowest_id(const std::vector<Job>& jobs) {
    using Item = std::pair<Time, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> busy;
    std::set<int> idle;
    std::vector<int> machine(jobs.size());
    int next_id = 0;
    for (int i : order_by_start(jobs)) {
        while (!busy.empty() && busy.top().first <= jobs[i].start) {  // 到这个时刻已经空出来的都挪进 idle
            idle.insert(busy.top().second);
            busy.pop();
        }
        int m;
        if (!idle.empty()) { m = *idle.begin(); idle.erase(idle.begin()); }
        else { m = next_id++; }
        busy.push({jobs[i].end(), m});
        machine[i] = m;
    }
    print("lowest_id", next_id, machine);
}

// erase_demo：multiset 里 erase(迭代器) 和 erase(键) 的区别
void erase_demo() {
    std::multiset<State, ByTime> s = {{5, 0}, {5, 1}, {7, 2}};
    auto a = s;
    a.erase(a.begin());                            // 删一个
    auto b = s;
    std::size_t removed = b.erase(State{5, 99});   // 删掉所有和 {5, ?} 等价的元素
    std::cout << "erase(iterator): size " << s.size() << " -> " << a.size() << '\n';
    std::cout << "erase(key {5,99}): size " << s.size() << " -> " << b.size()
              << " (removed " << removed << ")\n";
    std::set<State, ByTime> t;
    bool ok1 = t.insert({5, 0}).second;
    bool ok2 = t.insert({5, 1}).second;
    std::cout << "set with time-only comparator: insert {5,0} -> " << ok1
              << ", insert {5,1} -> " << ok2 << ", size " << t.size() << '\n';
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "erase_demo") { erase_demo(); return 0; }
    int n;
    std::cin >> n;
    std::vector<Job> jobs(n);
    for (auto& j : jobs) std::cin >> j.id >> j.start >> j.duration;
    scan(jobs);
    set_pair(jobs);
    multiset_time_only(jobs);
    pq(jobs);
    running_only(jobs);
    sweep(jobs);
    strict_endpoint(jobs);
    lowest_id(jobs);
    return 0;
}
