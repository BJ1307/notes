// 考场版：LeetCode 56 合并区间，C++17
// 输入：第一个数是区间个数 n，后面 n 对 "开始 结束"。输出合并后的区间，每行一个。
#include <algorithm>
#include <iostream>
#include <vector>

std::vector<std::vector<int>> merge(std::vector<std::vector<int>> intervals) {
    std::sort(intervals.begin(), intervals.end());      // 按开始排序，开始相同再按结束
    std::vector<std::vector<int>> out;
    for (const auto& iv : intervals) {
        if (!out.empty() and iv[0] <= out.back()[1])     // 开始不超过最后一段的结束：重叠
            out.back()[1] = std::max(out.back()[1], iv[1]);   // 延长，要取较大值
        else
            out.push_back(iv);                           // 不重叠：开一段新的
    }
    return out;
}

int main() {
    int n = 0;
    std::cin >> n;
    std::vector<std::vector<int>> intervals(n, std::vector<int>(2));
    for (auto& iv : intervals) std::cin >> iv[0] >> iv[1];
    for (const auto& iv : merge(intervals)) std::cout << iv[0] << ' ' << iv[1] << '\n';
    return 0;
}
