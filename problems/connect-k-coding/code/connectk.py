"""上半平面的“从底部插入”连 k 子（第 184 题，coding 面）。
棋盘是上半平面：列 x 可以是任意整数，行 y ≥ 0。黑白轮流选一列 x，把自己的棋子插到这一列的最底部（y = 0），
这一列原来的棋子全部往上移一格。横着或竖着连成 k 个同色就赢。
设计要点：只有被插入的那一列变了，所以新出现的连线一定经过这一列；竖线只要看最底下一段，横线要看这一列的每一行。
插入可能同时让对手也连成 k 个，规则要事先约定（tie_rule）。"""
import random

BLACK, WHITE = "B", "W"


class Game:
    def __init__(self, k=4, tie_rule="mover", diag=False, mode="bottom"):
        self.k = k
        self.diag = diag                     # 拓展 1：斜线也算
        self.mode = mode                     # 拓展 2：mode="top" 是普通四子棋，棋子落在这一列的最上面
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
        col = self.cols.setdefault(x, [])
        if self.mode == "top":
            col.append(self.turn)
            found = self.lines_at(x, len(col) - 1)
        else:
            col.insert(0, self.turn)
            found = self.lines_through(x)
        self.history.append((self.turn, x))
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
            if self.diag:
                for dy in (1, -1):           # 两条斜线：右上和右下
                    if self.count_dir(x, y, 1, dy) + self.count_dir(x, y, -1, -dy) - 1 >= k:
                        found.add(c)
        return found

    def count_dir(self, x, y, dx, dy):
        """从 (x, y) 出发沿 (dx, dy) 数同色的格子（含自己）。"""
        c, n = self.at(x, y), 0
        while self.at(x, y) == c:
            n += 1; x += dx; y += dy
        return n

    def lines_at(self, x, y):
        """拓展 2：只有 (x, y) 这一个格子变了：数经过它的四个方向。"""
        c = self.at(x, y)
        dirs = [(1, 0), (0, 1)] + ([(1, 1), (1, -1)] if self.diag else [])
        return {c} if any(self.count_dir(x, y, dx, dy) + self.count_dir(x, y, -dx, -dy) - 1 >= self.k for dx, dy in dirs) else set()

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


def full_scan(g):
    """检查用：扫描整个棋盘，返回所有有 k 连的颜色（不管是不是这一步造成的）。"""
    dirs = [(1, 0), (0, 1)] + ([(1, 1), (1, -1)] if g.diag else [])
    found = set()
    for x, col in g.cols.items():
        for y, c in enumerate(col):
            for dx, dy in dirs:
                if g.at(x - dx, y - dy) == c:
                    continue                 # 只从一段的起点开始数
                if g.count_dir(x, y, dx, dy) >= g.k:
                    found.add(c)
    return found


def check_incremental(games=300, k=3, width=6, diag=False, mode="bottom", seed=1):
    """随机对局：每一步都比较“只查一列（或一格）”和“全盘扫描”。返回比较的步数（不一致就抛异常）。"""
    rng = random.Random(seed)
    steps = 0
    for _ in range(games):
        g = Game(k, diag=diag, mode=mode)
        for _ in range(200):
            x = rng.randrange(width)
            w = g.play(x)
            steps += 1
            full = full_scan(g)
            if w is None:
                assert not full, (g.history, full)
            else:
                assert full and (w in full or w == "draw"), (g.history, w, full)
                break
    return steps
