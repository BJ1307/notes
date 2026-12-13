"""考场版：只检查“90 和 100 各一半”对每一段对手的结果，按段手算。"""
def pay(a, b):
    if a == b: return 0
    if a < b: return -pay(b, a)
    return 1 if a - 10 > b else (-1 if a - 10 < b else 0)
for seg in [(1, 79), (80, 80), (81, 89), (90, 90), (91, 99), (100, 100)]:
    vals = {(pay(90, b) + pay(100, b)) / 2 for b in range(seg[0], seg[1] + 1)}
    print(f"对手出 {seg[0]}–{seg[1]}：你的期望 {vals}")
