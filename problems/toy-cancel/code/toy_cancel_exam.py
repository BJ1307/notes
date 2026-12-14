def expected_collect_time(n):
    h = 0.0
    total = 0.0
    for k in range(n):
        h = (n + k * h) / (n - k)
        total += h
    return total


print(expected_collect_time(3))
print(expected_collect_time(20) / 2 ** 20)
