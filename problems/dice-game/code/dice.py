"""第 11 题 骰子游戏：四问共用一个类（第 43 格的类，加上第 45 格的 winner 方法）

来源：面试题练习 notebook 第 43、45 格（金标准，函数体原样保留，只去掉了末尾的测试打印）。"""
from bisect import bisect_left


class DiceGame:
    def _wins(self, die_a, sorted_b):
        return sum(bisect_left(sorted_b, x) for x in die_a)

    def win_probability(self, die_a, die_b):
        return self._wins(die_a, sorted(die_b)) / (len(die_a) * len(die_b))

    def alice_has_advantage(self, dice):
        return self.alice_advantage_choice(dice) is not None

    def alice_advantage_choice(self, dice):
        s = [sorted(d) for d in dice]

        def beats(i, j):
            return 2 * self._wins(s[i], s[j]) > len(s[i]) * len(s[j])

        c = 0
        for j in range(1, len(s)):
            if not beats(c, j):
                c = j
        return c if all(beats(c, j) for j in range(len(s)) if j != c) else None

    def alice_best_choice(self, dice):
        s = [sorted(d) for d in dice]
        k = len(s)
        best_i, best_j, best = -1, -1, -1.0
        for i in range(k):
            worst, reply = min((self._wins(s[i], s[j]) / (len(s[i]) * len(s[j])), j)
                               for j in range(k) if j != i)
            if worst > best:
                best_i, best_j, best = i, reply, worst
        return best_i, best_j, best

    def alice_win_probability(self, dice):
        return self.alice_best_choice(dice)[2]

    def winner(self, dice):
        s = [sorted(d) for d in dice]
        k = len(s)

        def result(i, j):
            diff = 2 * self._wins(s[i], s[j]) - len(s[i]) * len(s[j])
            return (diff > 0) - (diff < 0)

        best = -1
        for i in range(k):
            worst = 1
            for j in range(k):
                if j != i:
                    worst = min(worst, result(i, j))
                    if worst <= best:
                        break
            best = max(best, worst)
            if best == 1:
                break
        return ["Bob", "Tie", "Alice"][best + 1]
