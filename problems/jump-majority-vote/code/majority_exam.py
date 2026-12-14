def majority_element(nums):
    candidate, count = None, 0
    for x in nums:
        if count == 0:
            candidate = x
        count += 1 if x == candidate else -1
    return candidate


def majority_checked(nums):
    c = majority_element(nums)
    return c if nums.count(c) * 2 > len(nums) else None


def over_third(nums):
    c1, c2, n1, n2 = None, None, 0, 0
    for x in nums:
        if x == c1:
            n1 += 1
        elif x == c2:
            n2 += 1
        elif n1 == 0:
            c1, n1 = x, 1
        elif n2 == 0:
            c2, n2 = x, 1
        else:
            n1, n2 = n1 - 1, n2 - 1
    return [c for c in (c1, c2) if c is not None and nums.count(c) * 3 > len(nums)]


def majority_bits(nums):
    ans = 0
    for b in range(32):
        ones = sum((x >> b) & 1 for x in nums)
        if ones * 2 > len(nums):
            ans |= 1 << b
    return ans - (1 << 32) if ans >= 1 << 31 else ans
