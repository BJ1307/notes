import heapq


def allocate(jobs):                                   # jobs: [(开始, 时长), ...]
    order = sorted(range(len(jobs)), key=lambda i: jobs[i][0])
    heap, machine_of = [], [0] * len(jobs)            # 堆里放 (空闲时刻, 机器编号)
    for i in order:
        s, d = jobs[i]
        if heap and heap[0][0] <= s:                  # 最早空闲的来得及：复用
            _, m = heapq.heappop(heap)
        else:                                         # 否则新开，编号就是现有机器数
            m = len(heap)
        heapq.heappush(heap, (s + d, m))
        machine_of[i] = m
    return machine_of, len(heap)


if __name__ == "__main__":
    print(allocate([(0, 5), (2, 5), (5, 3)]))
    print(allocate([(0, 5), (1, 4), (5, 1), (5, 1)]))
