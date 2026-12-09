// 最近 k 个观测的方差，流式更新：精确（环形缓冲区 + 滑动 Welford）和三种省内存的近似。
#include <cmath>
#include <cstdio>
#include <deque>
#include <vector>
using namespace std;

struct Summary {              // 一组数的摘要：个数、均值、M2（离差平方和）
    double n = 0, mean = 0, M2 = 0;
};

// Chan 等人的合并公式：两组数的摘要 -> 合起来的摘要
Summary merge(const Summary& a, const Summary& b) {
    double n = a.n + b.n;
    if (n == 0) return {};
    double d = b.mean - a.mean;
    return {n, a.mean + d * b.n / n, a.M2 + b.M2 + d * d * a.n * b.n / n};
}

double sample_var(double n, double M2) { return n >= 2 ? M2 / (n - 1) : NAN; }

// 精确：O(k) 内存，每步 O(1)
class SlidingVariance {
    vector<double> buf;       // 环形缓冲区：最近 k 个原始数据
    size_t head = 0, n = 0;   // head：下一个写入位置（满了以后也是最老的数）；n：窗口里几个数
    double shift = 0;         // 参考值：内部只处理 x - shift，避免大数相减丢精度
    double mean = 0, M2 = 0;  // (x - shift) 的均值；离差平方和（平移不改变它）
public:
    explicit SlidingVariance(size_t k) : buf(k) {}
    double push(double x) {
        size_t k = buf.size();
        if (n == 0) shift = x;                // 第一个数当参考值
        double y = x - shift;
        if (n < k) {                          // 没满：Welford 加一个数
            ++n;
            double d = y - mean;
            mean += d / n;
            M2 += d * (y - mean);
        } else {                              // 满了：y 换掉最老的 old
            double old = buf[head] - shift;
            double new_mean = mean + (y - old) / k;
            M2 += (y - old) * (y - new_mean + old - mean);
            mean = new_mean;
            if (M2 < 0) M2 = 0;               // 舍入可能让它变成极小的负数
        }
        buf[head] = x;
        head = (head + 1) % k;
        if (n == k && head == 0) recompute(); // 每走完一圈从头算一次，均摊每步 O(1)
        return sample_var(n, M2);
    }
private:
    void recompute() {                        // 清掉累积的舍入误差，并把参考值挪到当前均值
        shift += mean;
        double s = 0;
        for (double v : buf) s += v - shift;
        mean = s / buf.size();
        M2 = 0;
        for (double v : buf) M2 += (v - shift - mean) * (v - shift - mean);
    }
};

// 近似一：指数加权，O(1) 内存
class EWVariance {
    double alpha, mean = 0, var = 0;
    bool started = false;
public:
    explicit EWVariance(double alpha) : alpha(alpha) {}
    static EWVariance for_window(size_t k) { return EWVariance(2.0 / (k + 1)); }
    double push(double x) {
        if (!started) { started = true; mean = x; var = 0; return NAN; }
        double d = x - mean;
        mean += alpha * d;
        var = (1 - alpha) * (var + alpha * d * d);
        return var;
    }
};

// 近似二：每 b 个数一个摘要，存最近 k/b 个，O(k/b) 内存
class BlockVariance {
    size_t b, m;
    deque<Summary> blocks;    // 完整块，最老的在前
    Summary cur;              // 正在填的块
public:
    BlockVariance(size_t k, size_t b) : b(b), m(k / b) {}
    double push(double x) {
        cur = merge(cur, {1, x, 0});
        if (cur.n == b) {
            blocks.push_back(cur);
            cur = {};
            if (blocks.size() > m) blocks.pop_front();
        }
        Summary tot = cur;
        size_t skip = (cur.n > 0 && blocks.size() == m) ? 1 : 0;   // 窗口不超过 k：丢掉最老的整块
        for (size_t i = skip; i < blocks.size(); ++i) tot = merge(tot, blocks[i]);
        return sample_var(tot.n, tot.M2);
    }
};

// 近似三：指数直方图（DGIM 式），桶大小 1, 2, 4, ...，每种大小最多 c 个，O(c log(k/c)) 内存
class ExpHistVariance {
    struct Bucket { Summary s; long long first; };   // 摘要，加上这段数据里最老那个数的时间
    long long k, c, t = -1;
    deque<Bucket> buckets;                            // 最老的在前，最新的在后
public:
    ExpHistVariance(long long k, long long c) : k(k), c(c) {}
    size_t size() const { return buckets.size(); }
    double push(double x) {
        ++t;
        buckets.push_back({{1, x, 0}, t});
        long long i = (long long)buckets.size() - 1;
        double sz = 1;
        while (true) {                                // 同一大小超过 c 个：合并最老的两个
            long long j = i;
            while (j >= 0 && buckets[j].s.n == sz) --j;
            if (i - j <= c) break;
            Bucket& a = buckets[j + 1];
            a.s = merge(a.s, buckets[j + 2].s);       // a 更老，合并后保留它的 first
            buckets.erase(buckets.begin() + (j + 2));
            i = j + 1;
            sz *= 2;
        }
        long long start = t - k + 1;                  // 窗口 = [start, t]
        while (!buckets.empty() && buckets.front().first + (long long)buckets.front().s.n - 1 < start)
            buckets.pop_front();
        Summary tot;
        for (size_t idx = 0; idx < buckets.size(); ++idx) {
            const Bucket& bk = buckets[idx];
            if (idx == 0 && bk.first < start) {       // 跨边界的最老桶：按窗口内的个数等比例缩小
                double inside = (double)(bk.first + (long long)bk.s.n - start);
                tot = merge(tot, {inside, bk.s.mean, bk.s.M2 * inside / bk.s.n});
            } else {
                tot = merge(tot, bk.s);
            }
        }
        return sample_var(tot.n, tot.M2);
    }
};

int main() {
    SlidingVariance ex(100);
    EWVariance ew = EWVariance::for_window(100);
    BlockVariance bl(100, 10);
    ExpHistVariance eh(100, 4);
    unsigned long long s = 1;
    double v[4] = {0, 0, 0, 0};
    for (int i = 0; i < 2000; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;   // 线性同余，生成 [0, 1) 的数
        double x = (s >> 11) * (1.0 / 9007199254740992.0);
        v[0] = ex.push(x); v[1] = ew.push(x); v[2] = bl.push(x); v[3] = eh.push(x);
    }
    printf("exact %.5f  ew %.5f  block %.5f  exphist %.5f (%zu buckets)\n", v[0], v[1], v[2], v[3], eh.size());
    return 0;
}
