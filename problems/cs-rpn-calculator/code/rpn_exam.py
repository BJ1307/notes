import math
import operator as op

OPS = {
    "+": (2, op.add),
    "-": (2, op.sub),
    "*": (2, op.mul),
    "/": (2, op.truediv),
    "neg": (1, op.neg),
    "sqrt": (1, math.sqrt),
    "pi": (0, lambda: 3.1415926),
}


def rpn(tokens, ops=OPS):
    stack = []
    for t in tokens:
        if t in ops:
            k, f = ops[t]
            if len(stack) < k:
                raise ValueError(f"{t!r} 需要 {k} 个数，栈里只有 {len(stack)} 个")
            args = stack[len(stack) - k:]
            del stack[len(stack) - k:]
            stack.append(f(*args))
        else:
            stack.append(float(t))
    if len(stack) != 1:
        raise ValueError(f"结束时栈里有 {len(stack)} 个数")
    return stack[0]
