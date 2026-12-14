#include <algorithm>
#include <cstdint>
#include <iostream>
#include <set>
#include <vector>

using Time = std::int64_t;

struct MachineState {
    Time next_free_time;
    int machine;
};

bool operator<(const MachineState& a, const MachineState& b) {
    if (a.next_free_time != b.next_free_time) return a.next_free_time < b.next_free_time;
    return a.machine < b.machine;
}

int main() {
    int n;
    std::cin >> n;
    std::vector<Time> start(n), duration(n);
    for (int i = 0; i < n; ++i) std::cin >> start[i] >> duration[i];

    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return start[a] < start[b]; });

    std::set<MachineState> states;
    std::vector<int> machine_of(n);
    int machines = 0;

    for (int i : order) {
        int m;
        if (states.empty() || states.begin()->next_free_time > start[i]) {
            m = machines++;
        } else {
            m = states.begin()->machine;
            states.erase(states.begin());
        }
        states.insert({start[i] + duration[i], m});
        machine_of[i] = m;
    }

    for (int i = 0; i < n; ++i) std::cout << machine_of[i] << '\n';
    std::cout << states.size() << '\n';
    return 0;
}
