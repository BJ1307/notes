// 第 22 题：推特帖子 → 每只股票每天的情绪特征（C++ 版，和 tweets.py 的 aggregate() 逐项一致）。
// 输入（标准输入）：每行一条帖子，用制表符分隔：天  分钟  作者编号  粉丝数  账号天数  正文
// 运行：./tweets clean < posts.tsv     （参数 raw 表示不清洗，用来对比）
// 输出：每行 信号日 代码 帖子数 看多数 看空数 看多程度 加权方向 分歧
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
using namespace std;

const set<string> TICKERS = {"ALFA", "BRVO", "CHRL", "DLTA", "ECHO", "FXTR", "GOLF", "HTEL", "INDI", "JLTT", "KILO",
                             "LIMA", "MIKE", "NOVA", "OSCR", "PAPA", "QBEC", "ROMO", "SIRR", "TNGO", "UNIF", "VICT",
                             "WHSK", "XRAY", "YANK", "ZULU", "ARGO", "BOLT", "CRUX", "DUNE"};
const unordered_set<string> POS = {"bullish", "buy", "buying", "long", "calls", "moon", "beat", "beats", "upgrade", "strong",
                                   "breakout", "undervalued", "rally", "green", "rip", "squeeze"};
const unordered_set<string> NEG = {"bearish", "sell", "selling", "short", "puts", "dump", "miss", "missed", "downgrade", "weak",
                                   "overvalued", "crash", "red", "bagholder", "fade", "puke"};
const unordered_set<string> NEGATORS = {"not", "no", "never", "isnt", "dont", "wont", "cant", "aint"};
const int CLOSE_CUTOFF = 15 * 60 + 45;   // 15:45 之前发的帖子算当天的信号

// 只把 A-Z 变成小写；中文、表情等非 ASCII 字节原样保留
string lower_ascii(string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = c - 'A' + 'a';
    return s;
}

bool is_alpha(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

// 切词：小写、去掉撇号，再按"不是小写字母、数字或 $"的字符切开；丢掉 $ 开头的词（代码单独处理）
vector<string> tokens(const string& text) {
    string t;
    for (char c : lower_ascii(text)) if (c != '\'') t += c;           // isn't → isnt
    vector<string> out;
    string cur;
    auto flush = [&]() { if (!cur.empty() && cur[0] != '$') out.push_back(cur); cur.clear(); };
    for (char c : t) {
        bool keep = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '$';
        if (keep) cur += c; else flush();
    }
    flush();
    return out;
}

// 扫描所有 $代码：$ 后面连续 1 到 5 个字母、之后不是字母。all_tags 记录全部匹配（包括股票池以外、重复的），用来判断刷屏
vector<string> cashtags(const string& text, int* n_all) {
    vector<string> out;
    int cnt = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '$') continue;
        size_t j = i + 1;
        while (j < text.size() && is_alpha(text[j])) ++j;           // j 停在第一个不是字母的位置
        size_t len = j - i - 1;
        if (len < 1 || len > 5) continue;                            // 0 个或超过 5 个字母：不是代码
        ++cnt;
        string tag = text.substr(i + 1, len);
        for (char& c : tag) c = toupper((unsigned char)c);
        if (TICKERS.count(tag) && find(out.begin(), out.end(), tag) == out.end()) out.push_back(tag);
    }
    if (n_all) *n_all = cnt;
    return out;
}

// 词典情绪：看多词 +1、看空词 −1，前面 3 个词以内有否定词就反过来
pair<int, int> sentiment(const string& text) {
    int pos = 0, neg = 0, last_neg = -10;
    vector<string> w = tokens(text);
    for (int k = 0; k < (int)w.size(); ++k) {
        if (NEGATORS.count(w[k])) { last_neg = k; continue; }
        int s = POS.count(w[k]) ? 1 : (NEG.count(w[k]) ? -1 : 0);
        if (s && k - last_neg <= 3) s = -s;
        if (s > 0) ++pos; else if (s < 0) ++neg;
    }
    return {pos, neg};
}

// 规范化文本：小写，把连续空白压成一个空格（用来找复制粘贴的刷屏）
string normalized(const string& text) {
    istringstream in(lower_ascii(text));
    string w, out;
    while (in >> w) out += (out.empty() ? "" : " ") + w;
    return out;
}

struct Acc { int n = 0, bull = 0, bear = 0; double wsum = 0, wtot = 0; vector<int> scores; };

int main(int argc, char** argv) {
    bool clean = !(argc > 1 && string(argv[1]) == "raw");
    map<pair<int, string>, Acc> acc;                 // (信号日, 代码) → 累加器；map 按 (日, 代码) 排好序
    set<pair<int, string>> seen;                     // (信号日, 规范化文本)
    string line;
    while (getline(cin, line)) {
        // 按制表符切出 6 个字段：正文里不会有制表符
        vector<string> f;
        size_t start = 0;
        for (int k = 0; k < 5; ++k) { size_t p = line.find('\t', start); f.push_back(line.substr(start, p - start)); start = p + 1; }
        f.push_back(line.substr(start));
        int day = stoi(f[0]), minute = stoi(f[1]), followers = stoi(f[3]), age = stoi(f[4]);
        const string& text = f[5];
        int n_all = 0;
        vector<string> tags = cashtags(text, &n_all);
        if (tags.empty()) continue;
        int d = minute < CLOSE_CUTOFF ? day : day + 1;                       // 收盘前 15 分钟以后的帖子归下一天
        if (clean) {
            if (text.rfind("RT @", 0) == 0) continue;                        // 转发
            if ((age < 30 && followers < 50) || n_all > 3) continue;          // 新号且没粉丝，或塞了太多代码
            if (!seen.insert({d, normalized(text)}).second) continue;        // 同一天已经出现过一模一样的内容
        }
        auto [p, n] = sentiment(text);
        int s = (p > n) - (p < n);
        double w = log1p((double)followers);
        for (const string& tg : tags) {
            Acc& a = acc[{d, tg}];
            ++a.n; a.bull += s > 0; a.bear += s < 0;
            a.wsum += w * s; a.wtot += w;
            a.scores.push_back(s);
        }
    }
    for (auto& [key, a] : acc) {
        double mean = 0, var = 0;
        for (int s : a.scores) mean += s;
        mean /= a.n;
        for (int s : a.scores) var += (s - mean) * (s - mean);
        double dis = a.n > 1 ? sqrt(var / a.n) : 0.0;                        // 总体标准差，和 np.std 一样
        printf("%d %s %d %d %d %.12g %.12g %.12g\n", key.first, key.second.c_str(), a.n, a.bull, a.bear,
               log((1.0 + a.bull) / (1.0 + a.bear)), a.wtot > 0 ? a.wsum / a.wtot : 0.0, dis);
    }
    return 0;
}
