"""第 31 题：生产者通过消息把一个键值表同步给消费者，消息可能乱序、重复到达。

设计：
    每条消息 = (key, seq, op, value)。seq 是生产者的全局序列号，每发一条加 1，严格递增。
    插入和更新是同一种消息 PUT，带着这个键的**完整新值**；删除是 DEL 消息，同样带 seq。
    消费者对每个键只保留 seq 最大的那条消息的结果：PUT 存值，DEL 存一个"墓碑"（记住 seq，值为空）。
    新消息的 seq 不大于已存的 seq，就是旧消息或重复消息，直接丢掉。
为什么对：每个键的状态 = 收到的消息里 seq 最大的那条决定的状态；"取最大值"和到达顺序无关（交换律、结合律、幂等）。
"""
import heapq
import random
from dataclasses import dataclass

PUT, DEL, ADD = "PUT", "DEL", "ADD"     # ADD 只给 7 节的"增量消息"变体用


@dataclass(frozen=True)
class Message:
    key: str
    seq: int          # 全局序列号：生产者每发一条消息加 1，从 1 开始
    op: str           # PUT（插入或更新，带完整新值）/ DEL（删除）/ ADD（增量，只在变体里用）
    value: object = None


class Producer:
    """生产者：维护权威的表，每次修改都发出一条消息。"""

    def __init__(self):
        self.seq = 0
        self.state = {}
        self.log = []                        # 发出过的所有消息（模拟网络时用）

    def _emit(self, key, op, value=None):
        self.seq += 1                        # 序列号先加 1，保证严格递增
        m = Message(key, self.seq, op, value)
        self.log.append(m)
        return m

    def insert(self, key, value):
        self.state[key] = value
        return self._emit(key, PUT, value)   # 插入和更新发同一种消息：带完整的新值

    update = insert

    def delete(self, key):
        self.state.pop(key, None)
        return self._emit(key, DEL)          # 删除也要发消息，也要带序列号


class Consumer:
    """消费者：每个键只保留 seq 最大的那条消息的结果（值或墓碑）。

    entries[key] = (seq, alive, value)。alive=False 就是墓碑：这个键在 seq 这一刻被删除了。
    watermark：最大的 W，使得 1..W 号消息都已经收到（全局序列号连续时才能算）。
    """

    def __init__(self):
        self.entries = {}
        self.watermark = 0
        self._above = []                     # 已收到、但还不连续的序列号（最小堆）
        self._seen_above = set()
        self._gc_floor = 0                   # 上一次清理墓碑时的水位线

    def on_message(self, m):
        """处理一条消息，返回 True 表示应用了，False 表示是旧的或重复的、被丢掉。"""
        self._track(m.seq)
        cur = self.entries.get(m.key)
        if cur is not None and cur[0] >= m.seq:
            return False                     # 已经有同样新或更新的消息：丢掉
        if cur is None and m.seq <= self._gc_floor:
            return False                     # 这个键的墓碑已经被清理掉了，比清理线还老的消息一定是重复的
        self.entries[m.key] = (m.seq, m.op == PUT, m.value)   # DEL 也写进去：墓碑
        return True

    def _track(self, seq):
        """更新"连续收到的最大序列号"。"""
        if seq <= self.watermark or seq in self._seen_above:
            return
        heapq.heappush(self._above, seq)
        self._seen_above.add(seq)
        while self._above and self._above[0] == self.watermark + 1:
            self._seen_above.discard(heapq.heappop(self._above))
            self.watermark += 1

    def get(self, key):
        """查询：没有记录或者是墓碑都返回 None。"""
        e = self.entries.get(key)
        return e[2] if e is not None and e[1] else None

    def snapshot(self):
        return {k: v for k, (s, alive, v) in self.entries.items() if alive}

    def gc_tombstones(self):
        """清理 seq ≤ watermark 的墓碑。安全的理由：1..watermark 号消息都已经收到，
        不可能再来一条更老的、属于这个键的新消息；之后再来的 seq ≤ watermark 的消息只能是重复，会被丢掉。"""
        dead = [k for k, (s, alive, v) in self.entries.items() if not alive and s <= self.watermark]
        for k in dead:
            del self.entries[k]
        self._gc_floor = self.watermark
        return len(dead)


class NaiveConsumer:
    """错误示范：按到达顺序直接执行，删除就把键删掉（不留墓碑、不看序列号）。"""

    def __init__(self):
        self.state = {}

    def on_message(self, m):
        if m.op == PUT:
            self.state[m.key] = m.value
        else:
            self.state.pop(m.key, None)
        return True

    def get(self, key):
        return self.state.get(key)


class OrderedConsumer:
    """变体：消息是"增量"（比如 ADD：在原值上加一个数）时，不能只取最新的一条，必须按 seq 顺序逐条应用。
    做法：乱序到达的先放进缓冲区，等到下一个该应用的 seq 到了，再把连续的一段依次应用。"""

    def __init__(self):
        self.state = {}
        self.next_seq = 1
        self.pending = {}                    # seq → 还不能应用的消息

    def on_message(self, m):
        if m.seq < self.next_seq or m.seq in self.pending:
            return False                     # 已经应用过或已经在缓冲区：重复
        self.pending[m.seq] = m
        while self.next_seq in self.pending:   # 把从 next_seq 开始连续的消息依次应用
            self._apply(self.pending.pop(self.next_seq))
            self.next_seq += 1
        return True

    def _apply(self, m):
        if m.op == PUT:
            self.state[m.key] = m.value
        elif m.op == DEL:
            self.state.pop(m.key, None)
        else:                                # ADD
            self.state[m.key] = self.state.get(m.key, 0) + m.value

    def get(self, key):
        return self.state.get(key)

    def gap(self):
        """缓冲区里卡住了几条：等待中的消息数（实际系统里这时要向生产者请求重发缺失的那几条）。"""
        return len(self.pending)


def network(messages, seed=0, max_delay=20.0, p_dup=0.1):
    """模拟一个会乱序、会重复的网络：每条消息在发出时刻（= seq）之后随机延迟 [0, max_delay) 到达，
    以概率 p_dup 再多送一份（第二份另有独立的延迟）。返回按到达时间排序的消息列表。"""
    rng = random.Random(seed)
    out = []
    for m in messages:
        copies = 2 if rng.random() < p_dup else 1
        for _ in range(copies):
            out.append((m.seq + rng.random() * max_delay, m))
    out.sort(key=lambda x: x[0])
    return [m for _, m in out]


def random_ops(n_ops=500, n_keys=20, seed=0):
    """随机生成生产者的操作序列：插入/更新约七成，删除约三成。"""
    rng = random.Random(seed)
    p = Producer()
    for _ in range(n_ops):
        k = f"k{rng.randrange(n_keys)}"
        if rng.random() < 0.7:
            p.insert(k, rng.randrange(1000))
        else:
            p.delete(k)
    return p
