# 考场版：每一格还要掷几次（值迭代），以及在每一格掷一次以后公平价最多变多少
N, J = 100, {26: 79, 84: 31}                     # 10×10：梯子 26→79，蛇 84→31

def step(s, k):
    t = s + k
    return N if t >= N else J.get(t, t)

E = [0.0] * (N + 1)
for _ in range(2000):                            # 有蛇会绕回去，反复迭代到收敛
    for s in range(N - 1, 0, -1):
        if s not in J:
            E[s] = 1 + sum(E[step(s, k)] for k in range(1, 7)) / 6

print("从第 1 格出发平均掷", round(E[1], 3), "次；只和 A 做每局约赚", round(0.75 * E[1], 2))
for s in (5, 20, 25, 40, 78, 83, 98):
    ch = [1 + E[step(s, k)] - E[s] for k in range(1, 7)]
    print(f"第 {s:2d} 格：掷完以后公平价变化 {min(ch):+6.2f} 到 {max(ch):+6.2f}",
          "（1.5 wide 盖得住）" if max(map(abs, ch)) <= 0.75 else "（B 会来挑）")
