"""考场版：高度以 5 为单位，Hero 目标 a、Villain 目标 b。
Hero 的计划：招 a − 1 次再一次建完，第 2a − 1 步赢。
Villain 的武器：工人到 ⌈b/2⌉ 后每步都能“下一步就赢”（建一次就有 塔高 + 工人 ≥ b），Hero 只能一直摧毁。
这个连续威胁要在 Villain 第 a − 2 步之前摆好才拦得住 Hero：⌈b/2⌉ ≤ a − 2，也就是 b ≤ 2a − 4。"""
from math import ceil
def hero_wins(a, b):
    return b >= max(a, 2 * a - 3)
for a, b in [(5, 4), (4, 4), (3, 4), (4, 5), (6, 9)]:
    print(f"Hero {5*a} 对 Villain {5*b}：", "Hero 赢" if hero_wins(a, b) else "Villain 赢（拖到期限或直接赢）",
          "  Villain 连续威胁需要的工人", ceil(b / 2))
