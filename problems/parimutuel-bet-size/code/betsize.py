"""第 102 题：押 1 美元赚、押 5 美元亏；同样比例、不同深度的奖池。

记号同第 101 题：A 池 a、B 池 b（都是别人的钱），A 的真实胜率 p，你押 x 在 A 上，不抽水。
传 Fraction 进来，结果就是精确分数。
"""
from fractions import Fraction as Fr


def outcomes(x, a, b, p):
    """返回 (A 赢时拿回, A 赢时净赚, A 输时净赚, 期望净收益)。"""
    back = x * (a + b + x) / (a + x)      # 你占 A 池的比例 x/(a+x)，分走整个总池 a + b + x
    win = back - x                        # = x·b/(a+x)：B 池里属于你的那一份
    lose = -x
    return back, win, lose, p * win + (1 - p) * lose


def own_price(x, a, b):
    """押完 x 以后的隐含胜率：你（和所有押 A 的人）每美元拿回它的倒数。"""
    return (a + x) / (a + b + x)


def ev_by_price(x, a, b, p):
    """同一个期望的另一种写法：金额 × (真实胜率 / 自己押完后的价格 − 1)。"""
    return x * (p / own_price(x, a, b) - 1)


def breakeven(a, b, p):
    """期望为 0 的金额：价格被推到真实胜率 p 的那一笔。"""
    return p * b / (1 - p) - a


def dollar_by_dollar(a, b, p, n):
    """第 1、2、…、n 个 1 美元各自让期望增加多少：E(k) − E(k − 1)。"""
    ev = [outcomes(Fr(k), a, b, p)[3] if k else Fr(0) for k in range(n + 1)]
    return [ev[k] - ev[k - 1] for k in range(1, n + 1)]
