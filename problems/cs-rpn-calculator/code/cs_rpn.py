"""第 341 题（citsec onsite，QR 四面 coding）：逆波兰表达式（后缀表达式）计算器。

输入是字符串列表，比如 ['1', '2', '3', '*', '+']（= 1 + 2 × 3）。运算符有名字、元数（arity）、函数；
常数（比如截断的 π）就是 0 元运算符。
"""
import inspect
import math
import operator as op
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Operator:
    name: str
    arity: int                      # 吃掉栈顶几个数；-1 表示吃掉整个栈（可变元）
    func: Callable[..., float]


class RPNError(ValueError):
    """表达式不合法：栈不够、剩下多余的数、不认识的记号。"""


OPS: dict[str, Operator] = {}


def register(name, arity=None, table=OPS):
    """装饰器：把一个函数登记成运算符。不给 arity 时，用函数签名里的参数个数（*args 记为可变元）。"""
    def deco(f):
        a = arity
        if a is None:
            params = inspect.signature(f).parameters.values()
            a = -1 if any(p.kind == p.VAR_POSITIONAL for p in params) else len(params)
        table[name] = Operator(name, a, f)
        return f
    return deco


for _name, _f in {"+": op.add, "-": op.sub, "*": op.mul, "/": op.truediv, "^": op.pow}.items():
    OPS[_name] = Operator(_name, 2, _f)       # 参数按“书写顺序”传：a b - 是 a − b
OPS["neg"] = Operator("neg", 1, op.neg)
OPS["sqrt"] = Operator("sqrt", 1, math.sqrt)
OPS["pi"] = Operator("pi", 0, lambda: 3.1415926)   # 题目里的“截断的 π”
register("max3")(lambda a, b, c: max(a, b, c))
register("sum")(lambda *xs: sum(xs))


def parse_number(tok):
    """只接受普通的数字写法；'nan'、'inf'、'1_000' 这种 float() 也能读的写法不当成数字。"""
    t = tok.strip().lower()
    if t != tok or any(w in t for w in ("nan", "inf", "_")):
        raise RPNError(f"不认识的记号 {tok!r}")
    try:
        return float(t)
    except ValueError:
        raise RPNError(f"不认识的记号 {tok!r}") from None


def evaluate(tokens, ops=OPS, trace=None):
    """从左到右扫一遍：数字压栈；运算符弹出 arity 个数（恢复书写顺序后传给函数），结果压栈。
    最后栈里必须恰好剩一个数。trace 是列表时，记下每一步之后的栈。"""
    stack = []
    for tok in tokens:
        if tok in ops:                                  # 先查运算符表：常数名、'inf' 之类的名字优先当运算符
            o = ops[tok]
            k = len(stack) if o.arity < 0 else o.arity
            if len(stack) < k:
                raise RPNError(f"{tok!r} 需要 {k} 个数，栈里只有 {len(stack)} 个")
            args = stack[len(stack) - k:]                # 栈顶 k 个，保持书写顺序
            del stack[len(stack) - k:]
            stack.append(o.func(*args))
        else:
            stack.append(parse_number(tok))
        if trace is not None:
            trace.append((tok, list(stack)))
    if len(stack) != 1:
        raise RPNError(f"表达式结束时栈里有 {len(stack)} 个数，应该恰好 1 个")
    return stack[0]


PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}
RIGHT = {"^"}


def to_rpn(infix_tokens):
    """调度场算法（shunting-yard）：中缀 → 后缀。只处理二元运算符和括号。"""
    out, st = [], []
    for t in infix_tokens:
        if t in PREC:
            while st and st[-1] in PREC and (PREC[st[-1]] > PREC[t] or (PREC[st[-1]] == PREC[t] and t not in RIGHT)):
                out.append(st.pop())
            st.append(t)
        elif t == "(":
            st.append(t)
        elif t == ")":
            while st[-1] != "(":
                out.append(st.pop())
            st.pop()
        else:
            out.append(t)
    while st:
        out.append(st.pop())
    return out


def interviewee_solution(x):
    """面经里的写法（运算符名改成 my_pi），用来对照它的几个细节问题。"""
    class operator:
        def __init__(self, t):
            self.arity = t[0]
            self.function = t[1]

        def func(self, *args):
            return self.function(*args)

        def get_arity(self):
            return self.arity

    operator_dict = {
        '+': (2, lambda x, y: x + y),
        '*': (2, lambda x, y: x * y),
        '-': (2, lambda x, y: y - x),
        '/': (2, lambda x, y: y / x),
        'my_pi': (0, lambda: 3.1415926),
    }
    s = []
    for item in x:
        try:
            s.append(float(item))
        except:  # noqa: E722  （原文就是裸 except）
            o = operator(operator_dict[item])
            elements = []
            for i in range(o.get_arity()):
                elements.append(s.pop())
            s.append(o.func(*elements))
    return s[-1]


def heights(tokens, ops=OPS):
    """每读一个记号之后的栈高度（数字 +1，k 元运算符 1 − k），不做任何计算。"""
    h, out = 0, []
    for t in tokens:
        h += (1 - (h if ops[t].arity < 0 else ops[t].arity)) if t in ops else 1
        out.append(h)
    return out


def random_infix(rng, depth=6):
    """随机的中缀表达式记号（个位数、+ − × /、括号），用来和 Python 自己的 eval 对照。"""
    toks = [str(rng.randint(1, 9))]
    for _ in range(rng.randint(1, depth)):
        toks += [rng.choice("+-*/"), "(", str(rng.randint(1, 9)), rng.choice("+-*"), str(rng.randint(1, 9)), ")"]
    return toks


def random_check(evaluator, trials=2000, seed=0):
    """随机中缀表达式 → 调度场算法转成后缀 → evaluator 求值，和 Python 的 eval 比较。返回 (比较的个数, 最大误差)。"""
    import random
    rng = random.Random(seed)
    n, worst = 0, 0.0
    for _ in range(trials):
        toks = random_infix(rng)
        try:
            want = eval(" ".join(toks))
        except ZeroDivisionError:
            continue
        worst = max(worst, abs(evaluator(to_rpn(toks)) - want)); n += 1
    return n, worst
