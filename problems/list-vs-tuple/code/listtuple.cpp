// 第 52 题：list / tuple 在 C++ 里的对应物。输入一行：模式
//   growth N   std::vector 逐个 push_back 时容量怎么长（对照 Python list 的扩容）
//   shallow    "const 是浅的"：const 的容器里放的是指针/引用时，指向的东西照样能改（对照"tuple 里放 list"）
//   map        std::vector 能当 std::map 的键：map 存的是键的拷贝而且不让改（对照 Python 为什么不让 list 当键）
//   sizes      几种定长 / 变长容器本身占几个字节
#include <array>      // std::array：长度写在类型里、编译期固定（最像"定长的 tuple"）
#include <cstdio>     // std::printf
#include <iostream>
#include <map>        // std::map：按 operator< 排序的平衡树
#include <string>
#include <tuple>      // std::tuple：每个位置可以是不同类型
#include <vector>     // std::vector：可变长数组（最像 Python list）

// 打印一个 vector 的内容，例如 [1, 2, 3]
std::string show(const std::vector<int>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
    return s + "]";
}

// growth：size() 是元素个数，capacity() 是已经分配好的槽位数；装满了再 push_back 才重新分配
void growth(int n) {
    std::vector<int> v;
    std::size_t cap = v.capacity();
    std::printf("len %zu cap %zu\n", v.size(), cap);
    for (int i = 0; i < n; ++i) {
        v.push_back(i);
        if (v.capacity() != cap) {                       // 容量变了：发生了一次"申请新数组 + 搬运旧元素"
            cap = v.capacity();
            std::printf("len %zu cap %zu\n", v.size(), cap);
        }
    }
}

// 一个"只读"的记录：成员是指向外部数据的指针
struct Holder {
    int id;
    std::vector<int>* data;                              // 指针本身不能改，但它指向的 vector 能改
};

void shallow() {
    std::vector<int> v{2};
    const Holder h{1, &v};                               // h 是 const：h.id、h.data 这两个成员都不能再赋值
    // h.id = 5;                                         // 编译错误：assignment of member 'id' in read-only object
    h.data->push_back(3);                                // 可以：const 只管到"指针"这一层，不管指向的对象
    std::printf("const Holder 里的 vector 现在是 %s\n", show(v).c_str());

    const std::tuple<int, std::vector<int>&> t(1, v);    // 一个 const 的 tuple，第 1 个位置存的是"引用"
    std::get<1>(t).push_back(4);                         // 可以：引用的 const 没有意义，拿到的仍是可改的 vector&
    std::printf("const tuple<int, vector&> 里的 vector 现在是 %s\n", show(v).c_str());

    const std::tuple<int, std::vector<int>> owned(1, std::vector<int>{2});   // 这次 vector 直接存在 tuple 里
    // std::get<1>(owned).push_back(3);                  // 编译错误：get 返回 const vector&，不能 push_back
    std::printf("const tuple<int, vector> 里的 vector 是 %s，改不了\n", show(std::get<1>(owned)).c_str());
}

void map_demo() {
    std::map<std::vector<int>, std::string> m;           // vector 有 operator<（逐个元素比较），所以能当键
    std::vector<int> key{1, 2};
    m[key] = "AAPL";                                     // map 把 key 拷贝一份存进树里，树里那份是 const 的
    key.push_back(4);                                    // 改的是外面这份，树里那份不受影响
    std::printf("改了外面的 key 之后：m.count(%s) = %zu\n", show(key).c_str(), m.count(key));
    std::printf("用旧内容查：m.count([1, 2]) = %zu\n", m.count(std::vector<int>{1, 2}));
    for (const auto& kv : m) std::printf("树里的键：%s -> %s\n", show(kv.first).c_str(), kv.second.c_str());
}

void sizes() {
    std::printf("sizeof(std::array<int, 3>)        = %zu\n", sizeof(std::array<int, 3>));          // 3 个 int 就地存放
    std::printf("sizeof(std::tuple<int, double>)   = %zu\n", sizeof(std::tuple<int, double>));     // 4 + 对齐 4 + 8
    std::printf("sizeof(std::vector<int>)          = %zu\n", sizeof(std::vector<int>));            // 3 个指针，元素在堆上
    std::vector<int> v(3);
    std::printf("std::vector<int>(3) 堆上另占     = %zu\n", v.capacity() * sizeof(int));
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "growth") { int n; std::cin >> n; growth(n); }
    else if (mode == "shallow") shallow();
    else if (mode == "map") map_demo();
    else if (mode == "sizes") sizes();
    return 0;
}
