from collections import Counter


def unique_permutations(nums):
    count = Counter(nums)
    result = []
    path = []

    def backtrack():
        if len(path) == len(nums):
            result.append(path[:])
            return
        for x in count:
            if count[x] == 0:
                continue
            count[x] -= 1
            path.append(x)
            backtrack()
            path.pop()
            count[x] += 1

    backtrack()
    return result
