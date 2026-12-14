def make(k):
    cols = {}                                     # 列号 → 从下到上的棋子
    turn = "B"

    def at(x, y):
        col = cols.get(x)
        return col[y] if col is not None and y < len(col) else None

    def play(x):
        nonlocal turn
        col = cols.setdefault(x, [])
        col.insert(0, turn)                       # 插到最底部，其余上移
        win = set()
        r = 1
        while r < len(col) and col[r] == col[0]:  # 竖线：最底下一段
            r += 1
        if r >= k:
            win.add(col[0])
        for y, c in enumerate(col):               # 横线：这一列每一行
            n, left, right = 1, x - 1, x + 1
            while at(left, y) == c:
                n, left = n + 1, left - 1
            while at(right, y) == c:
                n, right = n + 1, right + 1
            if n >= k:
                win.add(c)
        mover, turn = turn, ("W" if turn == "B" else "B")
        if not win:
            return None
        return mover if len(win) > 1 else win.pop()   # 同时连成：下这一步的人赢

    return play


if __name__ == "__main__":
    for k, moves in ((3, [0, 1, 0, 1, 0]), (3, [0, 5, 1, 6, 2]), (3, [0, 0, 2, 2, 1, 5, 1]), (2, [9, 0, 0, 1, 1])):
        play = make(k)
        res = [play(x) for x in moves]
        print(f"k = {k}，依次下 {moves}：最后一步后赢家 {res[-1]}")
