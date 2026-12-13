"""考场版：最短可用的写法（字典存列，插到下标 0，只检查这一列）。"""
def make(k):
    cols, turn = {}, ["B"]
    at = lambda x, y: cols[x][y] if x in cols and y < len(cols[x]) else None
    def play(x):
        col = cols.setdefault(x, [])
        col.insert(0, turn[0])                    # 插到最底部
        win = set()
        r = 1
        while r < len(col) and col[r] == col[0]:  # 竖线：最底下一段
            r += 1
        if r >= k:
            win.add(col[0])
        for y, c in enumerate(col):               # 横线：这一列每一行
            n, l, rr = 1, x - 1, x + 1
            while at(l, y) == c:
                n += 1; l -= 1
            while at(rr, y) == c:
                n += 1; rr += 1
            if n >= k:
                win.add(c)
        mover = turn[0]
        turn[0] = "W" if mover == "B" else "B"
        return (mover if len(win) > 1 else win.pop()) if win else None
    return play

play = make(2)
print([play(x) for x in [9, 0, 0, 1, 1]])         # 最后一步两人同时连成，按“下的人赢”
