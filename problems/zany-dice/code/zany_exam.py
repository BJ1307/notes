import numpy as np

def choose(n, k, s, t, T=1000, c=0.8):
    """n: 每个骰子的面数；k: 掷过几次；s: 掷出的总和；t: 已经掷了几次。返回要掷的骰子编号。"""
    n, k, s = (np.asarray(a, float) for a in (n, k, s))
    m = (5.5 * n + s) / (n + k)            # 后验均值：n 个面 = n 次平均 5.5 的“虚拟观测”
    v = 8.25 / (n + k)                     # 后验方差：面越少、掷得越少，越不确定
    return int(np.argmax(m + c * np.sqrt(v * np.log(max(T - t, 2)))))   # 剩得越多越愿意探索

def play(num_faces, roll, T=1000):
    """num_faces: 20 个面数；roll(i): 掷第 i 个骰子，返回点数。"""
    k, s, total = np.zeros(len(num_faces)), np.zeros(len(num_faces)), 0
    for t in range(T):
        i = choose(num_faces, k, s, t, T)
        y = roll(i)
        k[i] += 1; s[i] += y; total += y
    return total

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = np.floor(3 * (1000 / 3) ** rng.random(20)).astype(int)
    faces = [rng.integers(1, 11, size=m) for m in n]
    print("面数：", " ".join(str(x) for x in sorted(n)))
    print("我的策略：", play(n, lambda i: faces[i][rng.integers(len(faces[i]))]))
    print("上限（事先知道哪个最好）：", round(1000 * max(f.mean() for f in faces)))
