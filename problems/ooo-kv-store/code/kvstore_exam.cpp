#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;

struct Msg {
    string key;
    uint64_t seq;
    bool del;
    string value;
};

class Producer {
    uint64_t seq_ = 0;

public:
    Msg put(const string& k, const string& v) { return {k, ++seq_, false, v}; }
    Msg del(const string& k) { return {k, ++seq_, true, ""}; }
};

class Consumer {
    struct Entry {
        uint64_t seq;
        bool alive;
        string value;
    };
    unordered_map<string, Entry> m_;

public:
    bool onMessage(const Msg& x) {
        auto it = m_.find(x.key);
        if (it != m_.end() && it->second.seq >= x.seq) return false;
        m_[x.key] = Entry{x.seq, !x.del, x.value};
        return true;
    }

    optional<string> get(const string& k) const {
        auto it = m_.find(k);
        if (it == m_.end() || !it->second.alive) return nullopt;
        return it->second.value;
    }
};

int main() {
    Producer p;
    Consumer c;
    vector<Msg> log;
    string cmd;
    while (cin >> cmd) {
        if (cmd == "put") {
            string k, v;
            cin >> k >> v;
            log.push_back(p.put(k, v));
        } else if (cmd == "del") {
            string k;
            cin >> k;
            log.push_back(p.del(k));
        } else if (cmd == "deliver") {
            size_t i;
            cin >> i;
            cout << "#" << i << (c.onMessage(log[i - 1]) ? " applied" : " dropped") << "\n";
        } else if (cmd == "get") {
            string k;
            cin >> k;
            optional<string> v = c.get(k);
            cout << k << " = " << (v ? *v : "(none)") << "\n";
        }
    }
    return 0;
}
