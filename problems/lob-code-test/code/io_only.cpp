// 对照：只读输入、按同样的格式输出（档位全写 0），不维护订单簿。用来量“读写文本”本身要多久。
#include <cstdio>
using ll = long long;

int main() {
    char hdr[128];
    if (std::scanf("%127s", hdr) != 1) return 0;
    std::printf("timestamp,price,side");
    for (int k = 0; k < 5; ++k) std::printf(",bp%d,bq%d", k, k);
    for (int k = 0; k < 5; ++k) std::printf(",ap%d,aq%d", k, k);
    std::printf("\n");
    ll t, id, p, q;
    char s, a;
    while (std::scanf("%lld,%c,%c,%lld,%lld,%lld", &t, &s, &a, &id, &p, &q) == 6) {
        std::printf("%lld,%lld,%c", t, p, s);
        for (int k = 0; k < 20; ++k) std::printf(",%lld", (ll)k);
        std::printf("\n");
    }
}
