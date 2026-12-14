"""找出一个模块里“默认值是可变对象”的函数参数：默认值就存在函数对象上，所以直接看 inspect.signature。"""
import inspect
import types

MUTABLE = (list, dict, set, bytearray)


def mutable_defaults(module):
    found = []
    for name, obj in vars(module).items():
        if isinstance(obj, types.FunctionType) and obj.__module__ == module.__name__:
            for pname, p in inspect.signature(obj).parameters.items():
                if isinstance(p.default, MUTABLE):
                    found.append((name, pname, type(p.default).__name__))
    return found


if __name__ == "__main__":
    import defaults_demo
    for row in mutable_defaults(defaults_demo):
        print(*row)
