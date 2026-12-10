// 第 33 题：修好以后的完整程序（保留原题的类结构，每一行都有注释）
//
// 读入格式（标准输入）：
//   第一行是模式：demo / trace / solve
//   demo  ：不需要别的输入，跑题面例子和自己加的测试，逐个检查
//   trace ：再读 n 和 n 行 "编号 开始 时长"，打印每处理一个任务后集合里有什么
//   solve ：同样读 n 个任务，按输入顺序打印每个任务的机器编号，最后打印机器总数

#include <algorithm>   // std::sort, std::max
#include <cstdint>     // std::int64_t：64 位整数，时间相加不容易溢出
#include <iostream>    // std::cin, std::cout
#include <map>         // std::map：编号 -> 机器，打印时用
#include <set>         // std::set：有序、不重复的集合（红黑树）
#include <string>      // std::string：读模式字符串
#include <utility>     // std::pair
#include <vector>      // std::vector：可变长数组

using Time = std::int64_t;  // 给 64 位整数起个别名 Time，代码里一眼看出"这是时间"

// ---------------------------------------------------------------- 任务
class Job {
public:
    // 构造函数：用冒号后面的"初始化列表"把三个参数存进成员变量
    Job(int id, Time start, Time duration)
        : id_(id), start_(start), duration_(duration) {}

    int id() const { return id_; }               // const：这个函数不改对象
    Time start() const { return start_; }
    Time duration() const { return duration_; }
    Time end() const { return start_ + duration_; }  // 占用 [start, end)，end 这一刻已经空出来

private:                                         // 外面只能通过上面的函数读，不能直接改
    int id_;
    Time start_;
    Time duration_;
};

// ---------------------------------------------------------------- 机器和机器状态
struct Machine {      // struct 和 class 一样，只是成员默认是 public
    int id;
};

struct MachineState {
    Time next_free_time;  // 这台机器下一次空闲的时刻
    Machine machine;      // 是哪台机器
};

// 修复 1 + 修复 5：std::set 需要知道两个元素谁排前面。
// 先比空闲时间（最早空闲的排在 begin()）；时间相同再比机器编号，
// 否则两台不同的机器会被 set 当成"同一个元素"，第二台插不进去。
bool operator<(const MachineState& a, const MachineState& b) {
    if (a.next_free_time != b.next_free_time) {
        return a.next_free_time < b.next_free_time;
    }
    return a.machine.id < b.machine.id;
}

// ---------------------------------------------------------------- 结果
struct Assignment {
    int job_id;
    int machine_id;
};

struct AllocationResult {
    std::vector<Assignment> assignments;  // 按处理顺序（开始时间从早到晚）
    int machine_count = 0;                // 用了几台机器；= 0 是"默认成员初始化"
};

class MachinePool {  // 负责发新机器的编号：0, 1, 2, ...
public:
    Machine create_machine() { return Machine{next_id_++}; }  // 先用 next_id_，再把它加 1

private:
    int next_id_ = 0;
};

// ---------------------------------------------------------------- 核心：分配
AllocationResult allocate(const std::vector<Job>& jobs) {   // const&：只读引用，不复制整个数组
    // 修复 6：贪心要求按开始时间从早到晚处理；set 只给机器排序，不会给输入排序
    std::vector<Job> sorted_jobs = jobs;                    // 复制一份，不改调用方的数据
    std::sort(sorted_jobs.begin(), sorted_jobs.end(),
              [](const Job& a, const Job& b) {              // lambda：临时写的比较函数
                  if (a.start() != b.start()) return a.start() < b.start();
                  return a.id() < b.id();                   // 开始时间相同按编号，结果可复现
              });

    MachinePool pool;
    std::set<MachineState> states;   // 不变式：每台已创建的机器在这里恰好一条"最新状态"
    AllocationResult result;

    for (const Job& job : sorted_jobs) {                    // 范围 for：依次取出每个任务（只读引用）
        Machine machine;
        // 修复 2：先判空，空集合的 begin() 等于 end()，不能解引用
        if (states.empty() || states.begin()->next_free_time > job.start()) {
            machine = pool.create_machine();                // 没有机器，或者最早空闲的也赶不上：新开
        } else {
            machine = states.begin()->machine;              // 先把机器复制出来（值，不是引用）
            states.erase(states.begin());                   // 修复 4：删掉这台机器的旧状态
        }
        // insert 返回 pair<迭代器, 是否插入成功>；有了修复 5 这里一定成功
        bool inserted = states.insert(MachineState{job.end(), machine}).second;
        if (!inserted) {
            std::cerr << "BUG: state of machine " << machine.id << " was not inserted\n";
        }
        result.assignments.push_back(Assignment{job.id(), machine.id});
    }

    // 修复 3：set 里每台机器恰好一条，所以它的大小就是机器数
    result.machine_count = static_cast<int>(states.size());
    return result;
}

// ---------------------------------------------------------------- 自己写的检查
// 扫描线：同一时刻最多有几个任务在进行。这是机器数的下界，贪心恰好达到它（第 5 节证明）。
int max_overlap(const std::vector<Job>& jobs) {
    std::vector<std::pair<Time, int>> events;               // (时刻, +1 开始 / -1 结束)
    for (const Job& j : jobs) {
        events.push_back({j.start(), +1});
        events.push_back({j.end(), -1});
    }
    std::sort(events.begin(), events.end());                // pair 先比时刻，再比第二项：-1 排在 +1 前
    int cur = 0, best = 0;
    for (const auto& [t, d] : events) {                     // 结构化绑定：把 pair 拆成 t 和 d
        (void)t;                                            // 只用 d；这句让编译器别警告"t 没用"
        cur += d;
        best = std::max(best, cur);
    }
    return best;
}

// 检查一份分配：每个任务分到一台机器、同一台机器上的任务不重叠、机器数等于下界
std::string verify(const std::vector<Job>& jobs, const AllocationResult& r) {
    std::map<int, int> machine_of;                          // 任务编号 -> 机器编号
    for (const Assignment& a : r.assignments) machine_of[a.job_id] = a.machine_id;
    if (machine_of.size() != jobs.size()) return "some job is missing";
    std::map<int, std::vector<std::pair<Time, Time>>> by_machine;
    for (const Job& j : jobs) by_machine[machine_of[j.id()]].push_back({j.start(), j.end()});
    for (auto& [m, iv] : by_machine) {
        std::sort(iv.begin(), iv.end());
        for (std::size_t k = 0; k + 1 < iv.size(); ++k) {
            if (iv[k].second > iv[k + 1].first) return "overlap on machine " + std::to_string(m);
        }
    }
    if (static_cast<int>(by_machine.size()) != r.machine_count) return "count does not match the assignment";
    if (r.machine_count != max_overlap(jobs)) return "not optimal";
    return "OK";
}

void print_result(const AllocationResult& result) {
    for (const Assignment& a : result.assignments) {
        std::cout << "Job " << a.job_id << " -> Machine " << a.machine_id << '\n';
    }
    std::cout << "Total machines: " << result.machine_count << '\n';
}

std::vector<Job> read_jobs() {
    int n;
    std::cin >> n;
    std::vector<Job> jobs;
    jobs.reserve(n);                                        // 预先留好空间，push_back 时不用反复搬家
    for (int i = 0; i < n; ++i) {
        int id;
        Time s, d;
        std::cin >> id >> s >> d;
        jobs.emplace_back(id, s, d);                        // 直接在数组里构造 Job(id, s, d)
    }
    return jobs;
}

// trace 模式：和 allocate 一样的循环，但每一步打印集合里的内容
void trace(const std::vector<Job>& jobs) {
    std::vector<Job> sorted_jobs = jobs;
    std::sort(sorted_jobs.begin(), sorted_jobs.end(),
              [](const Job& a, const Job& b) { return a.start() < b.start(); });
    MachinePool pool;
    std::set<MachineState> states;
    for (const Job& job : sorted_jobs) {
        Machine machine;
        std::string action;
        if (states.empty() || states.begin()->next_free_time > job.start()) {
            machine = pool.create_machine();
            action = "new";
        } else {
            machine = states.begin()->machine;
            states.erase(states.begin());
            action = "reuse";
        }
        states.insert(MachineState{job.end(), machine});
        std::cout << job.id() << ' ' << job.start() << ' ' << job.end() << ' '
                  << action << ' ' << machine.id << " |";
        for (const MachineState& s : states) {              // set 按 operator< 的顺序遍历
            std::cout << ' ' << s.next_free_time << ':' << s.machine.id;
        }
        std::cout << '\n';
    }
}

int main() {
    std::ios::sync_with_stdio(false);                       // 输入输出加速（大数据时有用）
    std::string mode;
    std::cin >> mode;
    if (mode == "demo") {
        // 题面例子 + 自己加的测试：每个测试是 (名字, 任务列表)
        std::vector<std::pair<std::string, std::vector<Job>>> tests = {
            {"example", {Job(0, 0, 5), Job(1, 2, 5), Job(2, 5, 3)}},
            {"empty", {}},
            {"single", {Job(0, 3, 4)}},
            {"chain", {Job(0, 0, 3), Job(1, 3, 5), Job(2, 4, 1)}},
            {"equal_end", {Job(0, 0, 5), Job(1, 1, 4), Job(2, 5, 1), Job(3, 5, 1)}},
            {"unsorted", {Job(0, 10, 1), Job(1, 0, 1)}},
            {"all_overlap", {Job(0, 0, 10), Job(1, 1, 10), Job(2, 2, 10)}},
            {"back_to_back", {Job(0, 0, 1), Job(1, 1, 1), Job(2, 2, 1), Job(3, 3, 1)}},
            {"big_times", {Job(0, 4000000000LL, 5), Job(1, 4000000002LL, 5)}},
        };
        for (const auto& [name, jobs] : tests) {
            AllocationResult r = allocate(jobs);
            std::cout << name << ": machines=" << r.machine_count
                      << " lower_bound=" << max_overlap(jobs)
                      << " check=" << verify(jobs, r) << '\n';
        }
    } else if (mode == "trace") {
        trace(read_jobs());
    } else if (mode == "solve") {
        std::vector<Job> jobs = read_jobs();
        AllocationResult r = allocate(jobs);
        std::map<int, int> machine_of;
        for (const Assignment& a : r.assignments) machine_of[a.job_id] = a.machine_id;
        for (const Job& j : jobs) std::cout << machine_of[j.id()] << '\n';   // 按输入顺序
        std::cout << r.machine_count << '\n';
    }
    return 0;
}
