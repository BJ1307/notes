#include <algorithm>
#include <iostream>
#include <utility>
#include <vector>
using namespace std;

int carFleet(int target, const vector<int>& position, const vector<int>& speed) {
    vector<pair<int, int>> cars;
    for (size_t i = 0; i < position.size(); ++i) cars.push_back({position[i], speed[i]});
    sort(cars.begin(), cars.end(), greater<pair<int, int>>());
    int fleets = 0;
    double last = -1.0;
    for (const auto& [p, s] : cars) {
        double t = double(target - p) / s;
        if (t > last) {
            ++fleets;
            last = t;
        }
    }
    return fleets;
}

int main() {
    int target, n;
    cin >> target >> n;
    vector<int> position(n), speed(n);
    for (int i = 0; i < n; ++i) cin >> position[i];
    for (int i = 0; i < n; ++i) cin >> speed[i];
    cout << carFleet(target, position, speed) << "\n";
    return 0;
}
