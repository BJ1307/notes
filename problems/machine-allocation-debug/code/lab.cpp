// 第 33 题的"错误实验室"：一份正确的分配程序 + 一组固定测试 + 300 组随机对拍。
// mutants.py 会把这份代码改坏一处（"变异"），编译运行，看哪个测试能抓到它。
// 输出：每个固定测试一行 "名字 ok/WRONG"，最后一行 "random 错的组数/300"。

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

using Time = std::int64_t;

struct Job {
    int id;            // 编号就是 0, 1, ..., n-1
    Time start;
    Time duration;
    Time end() const { return start + duration; }
};

struct State {
    Time t;            // 这台机器下一次空闲的时刻
    int m;             // 机器编号
};

bool operator<(const State& a, const State& b) {
    if (a.t != b.t) return a.t < b.t;
    return a.m < b.m;
}

// 返回 (每个任务的机器编号, 打印出来的机器数)
std::pair<std::vector<int>, int> allocate(std::vector<Job> jobs) {
    std::sort(jobs.begin(), jobs.end(),
              [](const Job& a, const Job& b) { return a.start < b.start; });
    std::set<State> s;
    std::vector<int> machine_of(jobs.size(), -1);
    int next_id = 0;
    for (const Job& j : jobs) {
        int m;
        Time begin_at = j.start;
        if (s.empty() || s.begin()->t > j.start) {
            m = next_id++;
        } else {
            m = s.begin()->m;
            s.erase(s.begin());
        }
        s.insert(State{begin_at + j.duration, m});
        machine_of[j.id] = m;
    }
    int count = static_cast<int>(s.size());
    return {machine_of, count};
}

// ---------------------------------------------------------------- 检查（这部分不会被改坏）
int lower_bound_depth(const std::vector<Job>& jobs) {
    std::vector<std::pair<long long, int>> ev;
    for (const Job& j : jobs) {
        ev.push_back({(long long)j.start, +1});
        ev.push_back({(long long)j.start + (long long)j.duration, -1});
    }
    std::sort(ev.begin(), ev.end());
    int cur = 0, best = 0;
    for (const auto& e : ev) { cur += e.second; best = std::max(best, cur); }
    return best;
}

bool correct(const std::vector<Job>& jobs, const std::pair<std::vector<int>, int>& r) {
    const std::vector<int>& mo = r.first;
    int used = 0;
    for (std::size_t a = 0; a < jobs.size(); ++a) {
        if (mo[a] < 0) return false;
        used = std::max(used, mo[a] + 1);
        for (std::size_t b = a + 1; b < jobs.size(); ++b) {
            if (mo[a] != mo[b]) continue;
            long long s1 = jobs[a].start, e1 = s1 + jobs[a].duration;
            long long s2 = jobs[b].start, e2 = s2 + jobs[b].duration;
            if (s1 < e2 && s2 < e1) return false;      // 同一台机器上两个任务重叠
        }
    }
    int best = lower_bound_depth(jobs);
    return used == best && r.second == best;           // 用的台数和打印的台数都要等于下界
}

int main() {
    std::vector<std::pair<std::string, std::vector<Job>>> tests = {
        {"example",       {{0, 0, 5}, {1, 2, 5}, {2, 5, 3}}},
        {"single",        {{0, 3, 4}}},
        {"back_to_back",  {{0, 0, 1}, {1, 1, 1}, {2, 2, 1}, {3, 3, 1}}},
        {"reuse_chain",   {{0, 0, 3}, {1, 3, 5}, {2, 4, 1}}},
        {"gap",           {{0, 0, 2}, {1, 10, 2}, {2, 11, 2}}},
        {"equal_free",    {{0, 0, 5}, {1, 1, 4}, {2, 5, 1}, {3, 5, 1}}},
        {"unsorted",      {{0, 10, 1}, {1, 0, 1}}},
        {"big_times",     {{0, 2000000000, 500000000}, {1, 2100000000, 500000000}}},
    };
    std::vector<Job> same;                              // 40 个同时开始的任务
    for (int i = 0; i < 40; ++i) same.push_back({i, 0, 1 + i % 3});
    tests.push_back({"many_same_start", same});

    for (const auto& [name, jobs] : tests) {
        std::cout << name << ' ' << (correct(jobs, allocate(jobs)) ? "ok" : "WRONG") << '\n';
    }
    std::uint64_t x = 12345;                            // 线性同余随机数，结果可复现
    auto rnd = [&](int k) { x = x * 6364136223846793005ULL + 1442695040888963407ULL; return int((x >> 33) % k); };
    int wrong = 0;
    for (int t = 0; t < 300; ++t) {
        int n = 1 + rnd(12);
        std::vector<Job> jobs;
        for (int i = 0; i < n; ++i) jobs.push_back({i, rnd(20), 1 + rnd(6)});
        if (!correct(jobs, allocate(jobs))) ++wrong;
    }
    std::cout << "random " << wrong << "/300\n";
    return 0;
}
