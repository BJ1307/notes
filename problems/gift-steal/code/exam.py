"""考场版：v ≤ 50 时抢得 v、拿得 37.5；v > 50 时令 u = v − 50，抢 50 + u/2 − u²/100，拿 37.5 + u²/200。"""
for v in (20, 37.5, 45, 60, 80, 100):
    u = max(v - 50, 0)
    steal = v if v <= 50 else 50 + u / 2 - u * u / 100
    draw = 37.5 + u * u / 200
    print(v, steal, draw, "抢" if steal > draw else ("一样" if steal == draw else "拿"))
