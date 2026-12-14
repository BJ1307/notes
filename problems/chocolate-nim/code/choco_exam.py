def winning_move(m, n):
    if m == n:
        return None
    if m > n:
        return (0, m - n)
    return (1, n - m)
