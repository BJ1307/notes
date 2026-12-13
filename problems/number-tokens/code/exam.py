"""考场版：第 1 人选 a，第 2 人选 b，看第 3 人有哪些地方能拿一样多。"""
def shares(xs):
    s = sorted(range(3), key=lambda i: xs[i]); out = [0] * 3; lo = 0
    for k, i in enumerate(s):
        hi = (xs[i] + xs[s[k + 1]] + 1) // 2 if k < 2 else 101   # 一样近归大的
        out[i] = hi - lo; lo = hi
    return out
a, b = 75, 25
opts = {c: shares([a, b, c]) for c in range(101) if c not in (a, b)}
best = max(o[2] for o in opts.values())
good = [c for c in opts if opts[c][2] == best]
print("第 3 人最多拿", best, "，有", len(good), "个位置一样好")
print("第 1 人平均拿", sum(opts[c][0] for c in good) / len(good))     # 约 38
