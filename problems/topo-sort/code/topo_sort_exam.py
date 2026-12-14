def dependency_order(deps):
    remaining, dependents = {}, {}
    for node, ds in deps.items():
        remaining.setdefault(node, 0)
        for d in ds:
            remaining.setdefault(d, 0)
            remaining[node] += 1
            dependents.setdefault(d, []).append(node)
    order = [v for v, r in remaining.items() if r == 0]
    for v in order:
        for w in dependents.get(v, []):
            remaining[w] -= 1
            if remaining[w] == 0:
                order.append(w)
    if len(order) != len(remaining):
        raise ValueError("cycle")
    return order


if __name__ == "__main__":
    print(" ".join(dependency_order({"p": ["c1", "c2"], "c1": ["gc1", "gc2"]})))
    try:
        dependency_order({"a": ["b"], "b": ["a"]})
    except ValueError as e:
        print(e)
