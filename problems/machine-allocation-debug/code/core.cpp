// 第 33 题：最短的正确程序（和面试文件同样的结构，去掉了所有和算法无关的东西）
// 输入：n，然后 n 行 "开始 时长"；输出：每个任务的机器编号，最后一行是机器数。
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <set>
#include <vector>

using Time = std::int64_t;

struct MachineState {
    Time next_free_time;   // 这台机器什么时候空出来
    int machine;           // 哪台机器
};

// set 靠它排序：先比空闲时刻（最早空闲的排最前），一样再比机器编号（不同机器不会被当成同一个）
bool operator<(const MachineState& a, const MachineState& b) {
    if (a.next_free_time != b.next_free_time) return a.next_free_time < b.next_free_time;
    return a.machine < b.machine;
}

int main() {
    int n;
    std::cin >> n;
    std::vector<Time> start(n), duration(n);
    for (int i = 0; i < n; ++i) std::cin >> start[i] >> duration[i];

    // 第 1 步：按开始时间排序（排的是下标，这样输出还能按原来的顺序）
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return start[a] < start[b]; });

    std::set<MachineState> states;   // 第 2 步：每台机器一条 (空闲时刻, 编号)
    std::vector<int> machine_of(n);
    int machines = 0;

    for (int i : order) {            // 第 3 步：依次处理
        int m;
        if (states.empty() || states.begin()->next_free_time > start[i]) {
            m = machines++;                         // (a) 没有机器，或最早空闲的也来不及：新开
        } else {
            m = states.begin()->machine;            // (b) 最早空闲的来得及：记下它的编号……
            states.erase(states.begin());           //     ……再删掉它的旧记录
        }
        states.insert({start[i] + duration[i], m}); // (c) 它在 start + duration 再次空闲
        machine_of[i] = m;                          // (d) 记下分配
    }

    for (int i = 0; i < n; ++i) std::cout << machine_of[i] << '\n';
    std::cout << states.size() << '\n';            // 第 4 步：每台机器恰好一条，大小就是机器数
}
