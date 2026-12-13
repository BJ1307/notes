"""9^999 有几位：用对数估计；以及对手一直买入时该把他的交易看得多重。只用来核对页面里的手算。"""
from math import log10, log


def digits_by_log(base, exp):
    return int(exp * log10(base)) + 1


def digits_exact(base, exp):
    return len(str(base ** exp))


def posterior_error(k, eps=0.01, q=0.3):
    """我算错（真值高于我的卖价）的先验概率 eps；对手以概率 q 知道答案（知道就只在真值更高时买），
    否则随机买卖。看到他连续买了 k 次后，我算错的后验概率。"""
    like_wrong = (q + (1 - q) / 2) ** k      # 真值更高：知情的买，不知情的一半买
    like_right = ((1 - q) / 2) ** k          # 真值更低：知情的会卖，只有不知情的一半买
    odds = eps / (1 - eps) * like_wrong / like_right
    return odds / (1 + odds)


def buys_to_flip(eps=0.01, q=0.3):
    """后验超过 1/2 需要连续看到几次买入。"""
    ratio = (1 + q) / (1 - q)
    return log((1 - eps) / eps) / log(ratio)
