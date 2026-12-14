"""考场版：二十行以内。运算符表 = 名字 → (元数, 函数)；常数是 0 元运算符；参数按书写顺序传。"""
import math
import operator as op

OPS = {"+": (2, op.add), "-": (2, op.sub), "*": (2, op.mul), "/": (2, op.truediv),
       "neg": (1, op.neg), "sqrt": (1, math.sqrt), "pi": (0, lambda: 3.1415926)}

def rpn(tokens, ops=OPS):
    stack = []
    for t in tokens:
        if t in ops:
            k, f = ops[t]
            if len(stack) < k:
                raise ValueError(f"{t!r} 需要 {k} 个数")
            args = stack[len(stack) - k:]; del stack[len(stack) - k:]   # 栈顶 k 个，书写顺序
            stack.append(f(*args))
        else:
            stack.append(float(t))                    # 不是数字时 float 自己会抛 ValueError
    if len(stack) != 1:
        raise ValueError(f"最后剩 {len(stack)} 个数")
    return stack[0]

print(rpn(["1", "2", "3", "*", "+"]), rpn(["1", "2", "+", "3", "*"]), rpn(["1", "2", "-", "3", "*"]))
print(rpn(["1", "2", "pi", "*", "+"]), rpn(["8", "2", "/"]), rpn(["2", "sqrt"]))
