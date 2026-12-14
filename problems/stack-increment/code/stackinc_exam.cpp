// 考场版：LeetCode 1381 带增量操作的栈，三个操作都是 O(1)，C++17
// 输入：第一个数是 maxSize；之后每个操作：push x、pop、inc k val。每次 pop 输出一行结果。
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

class CustomStack {
    int cap;
    std::vector<long long> st;                   // 原始值：push 进来的数，之后不再改
    std::vector<long long> inc;                  // 便利贴：inc[i] 表示位置 0..i 都还要加这么多

public:
    explicit CustomStack(int maxSize) : cap(maxSize) {}

    void push(long long x) {
        if (static_cast<int>(st.size()) < cap) { // 满了就忽略
            st.push_back(x);
            inc.push_back(0);                    // 新元素没有欠账
        }
    }

    long long pop() {
        if (st.empty()) return -1;
        const int i = static_cast<int>(st.size()) - 1;   // 栈顶的位置
        if (i > 0) inc[i - 1] += inc[i];         // 欠账往下传
        const long long v = st[i] + inc[i];      // 真实值 = 原始值 + 自己身上的便利贴
        st.pop_back();
        inc.pop_back();
        return v;
    }

    void increment(int k, long long val) {
        const int i = std::min(k, static_cast<int>(st.size())) - 1;   // 受影响的最高位置
        if (i >= 0) inc[i] += val;               // 只在这一个位置记一笔
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    int cap = 0;
    std::cin >> cap;
    CustomStack s(cap);
    std::string op;
    while (std::cin >> op) {
        if (op == "push") {
            long long x = 0;
            std::cin >> x;
            s.push(x);
        } else if (op == "pop") {
            std::cout << s.pop() << '\n';
        } else {                                 // inc k val
            int k = 0;
            long long val = 0;
            std::cin >> k >> val;
            s.increment(k, val);
        }
    }
    return 0;
}
