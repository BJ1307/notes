// 考场版：LeetCode 198 打家劫舍，C++17
// 输入：第一个数是房子数 n，后面 n 个数是每家的钱。输出最多能偷到的钱。
#include <algorithm>
#include <iostream>
#include <vector>

long long rob(const std::vector<long long>& nums) {
    long long prev2 = 0;                         // f[i-2]：到上上家为止的最好
    long long prev1 = 0;                         // f[i-1]：到上一家为止的最好
    for (long long x : nums) {
        const long long cur = std::max(prev1, prev2 + x);   // 不偷，或者偷（接上上上家的最好）
        prev2 = prev1;                           // 往前滚一家
        prev1 = cur;
    }
    return prev1;
}

int main() {
    int n = 0;
    std::cin >> n;
    std::vector<long long> nums(n);
    for (long long& x : nums) std::cin >> x;
    std::cout << rob(nums) << '\n';
    return 0;
}
