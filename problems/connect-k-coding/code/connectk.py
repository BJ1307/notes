"""上半平面的“从底部插入”连 k 子（第 184 题，coding 面）。
棋盘是上半平面：列 x 可以是任意整数，行 y ≥ 0。黑白轮流选一列 x，把自己的棋子插到这一列的最底部（y = 0），
这一列原来的棋子全部往上移一格。横着或竖着连成 k 个同色就赢。
设计要点：只有被插入的那一列变了，所以新出现的连线一定经过这一列；竖线只要看最底下一段，横线要看这一列的每一行。
插入可能同时让对手也连成 k 个，规则要事先约定（tie_rule）。"""
import random

BLACK, WHITE = "B", "W"


class Game:
    def __init__(self, k=4, tie_rule="mover"):
        self.k = k
        self.cols = {}                       # x → 这一列从下到上的棋子列表
        self.turn = BLACK
        self.tie_rule = tie_rule             # 两人同时连成时：mover（下这一步的人赢）或 draw
        self.history = []
        self.winner = None

    def at(self, x, y):
        col = self.cols.get(x)
        return col[y] if col is not None and 0 <= y < len(col) else None

    def play(self, x):
        """在第 x 列底部插入当前玩家的棋子；返回赢家（None 表示继续）。"""
        if self.winner:
            raise ValueError("game over")
        self.cols.setdefault(x, []).insert(0, self.turn)
        self.history.append((self.turn, x))
        found = self.lines_through(x)
        mover = self.turn
        self.turn = WHITE if self.turn == BLACK else BLACK
        if not found:
            return None
        if len(found) == 1:
            self.winner = found.pop()
        else:
            self.winner = mover if self.tie_rule == "mover" else "draw"
        return self.winner

    def lines_through(self, x):
        """返回在第 x 列上有 k 连的颜色集合。"""
        col = self.cols[x]
        k, found = self.k, set()
        run = 1                              # 竖线：最底下的连续一段（上面整体平移，原来的竖线不变）
        while run < len(col) and col[run] == col[0]:
            run += 1
        if run >= k:
            found.add(col[0])
        for y, c in enumerate(col):          # 横线：这一列的每一个棋子都换了行，都要检查
            n = 1
            xl = x - 1
            while self.at(xl, y) == c:
                n += 1; xl -= 1
            xr = x + 1
            while self.at(xr, y) == c:
                n += 1; xr += 1
            if n >= k:
                found.add(c)
        return found

    def render(self, xmin=None, xmax=None):
        """文字棋盘（上面是高的行），只用来调试。"""
        if not self.cols:
            return ""
        xs = list(self.cols)
        xmin = min(xs) if xmin is None else xmin
        xmax = max(xs) if xmax is None else xmax
        h = max(len(c) for c in self.cols.values())
        rows = []
        for y in range(h - 1, -1, -1):
            rows.append("".join(self.at(x, y) or "." for x in range(xmin, xmax + 1)))
        return "\n".join(rows)


def random_game(k=4, width=7, seed=0, max_moves=500):
    """两个随机玩家在 width 列里随机选列，返回 (赢家, 步数)。"""
    rng = random.Random(seed)
    g = Game(k)
    for t in range(1, max_moves + 1):
        w = g.play(rng.randrange(width))
        if w:
            return w, t
    return None, max_moves
