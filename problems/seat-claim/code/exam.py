"""考场版：其他人都在 5 号位 claim。你在 k 号位 claim，你的循环是 1、2、…、k − 1 号位拿钱，k 号位拿 0。"""
pay = [10, 9, 8, 7, 6]
for k in range(2, 6):
    print(f"在 {k} 号位 claim：", sum(pay[:k - 1]), "/", k, "=", round(sum(pay[:k - 1]) / k, 3))
print("在 5 号位也不 claim：座位不再变，永远拿 6")
