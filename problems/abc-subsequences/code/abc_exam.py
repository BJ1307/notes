def count_abc(s):
    a = ab = abc = 0
    for ch in s:
        if ch == "a":
            a += 1
        elif ch == "b":
            ab += a
        elif ch == "c":
            abc += ab
    return abc


if __name__ == "__main__":
    for s in ["aabcc", "abacbac", "abbc"]:
        print(s, count_abc(s))
