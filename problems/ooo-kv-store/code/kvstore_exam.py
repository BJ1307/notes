from dataclasses import dataclass


@dataclass(frozen=True)
class Msg:
    key: str
    seq: int
    is_del: bool
    value: object = None


class Producer:
    def __init__(self):
        self.seq = 0

    def put(self, key, value):                       # 插入和更新是同一种消息
        self.seq += 1
        return Msg(key, self.seq, False, value)

    def delete(self, key):
        self.seq += 1
        return Msg(key, self.seq, True)


class Consumer:
    def __init__(self):
        self.e = {}                                  # 键 -> (序列号, 是否存在, 值)

    def on_message(self, m):
        old = self.e.get(m.key)
        if old is not None and old[0] >= m.seq:
            return False                             # 旧的或重复的：丢掉
        self.e[m.key] = (m.seq, not m.is_del, m.value)   # 删除也写进去：墓碑
        return True

    def get(self, key):
        x = self.e.get(key)
        return x[2] if x is not None and x[1] else None


if __name__ == "__main__":
    p, c = Producer(), Consumer()
    msgs = [p.put("A", 5), p.put("A", 7), p.delete("A")]
    for i in (0, 2, 1):                              # 到达顺序 #1、#3、#2
        print(f"#{msgs[i].seq}", "应用" if c.on_message(msgs[i]) else "丢掉")
    print("A =", c.get("A"))
