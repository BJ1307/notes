#include <cstdint>
#include <iostream>
#include <string>

std::uint64_t count_abc(const std::string& s) {
    std::uint64_t a = 0, ab = 0, abc = 0;
    for (char ch : s) {
        if (ch == 'a') ++a;
        else if (ch == 'b') ab += a;
        else if (ch == 'c') abc += ab;
    }
    return abc;
}

int main() {
    std::string s;
    while (std::cin >> s) std::cout << s << ' ' << count_abc(s) << '\n';
    return 0;
}
