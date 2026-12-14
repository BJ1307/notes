"""用模拟数据运行考场版代码（考场上 pets、claims 是面试官给的两张表）。"""
import sys
sys.path.insert(0, "code")
import petclaims as P
import petclaims_exam as E

pets, claims = P.make_data()
t = E.year_totals(pets, claims)
E.compare(E.make_X(t, {b: v[1] for b, v in P.BREEDS.items()}), t.y2)
