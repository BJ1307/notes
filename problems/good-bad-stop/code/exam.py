"""考场版：从小局面往上递推。"""
from fractions import Fraction as F
from functools import lru_cache
@lru_cache(None)
def V(g, b):
    if g == 0: return F(0)
    if b == 0: return F(g)
    return max(F(0), F(g, g + b) * (1 + V(g - 1, b)) + F(b, g + b) * (V(g, b - 1) - 1))
print(V(3, 2), V(2, 2), float(V(26, 26)))
