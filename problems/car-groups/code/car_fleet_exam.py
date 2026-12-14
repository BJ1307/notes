def car_fleet(target, position, speed):
    cars = sorted(zip(position, speed), reverse=True)    # 离终点最近的车先处理
    fleets, last = 0, -1.0
    for p, s in cars:
        t = (target - p) / s                              # 单独开到终点要多久
        if t > last:                                      # 追不上前面的车队：新车队
            fleets, last = fleets + 1, t
    return fleets


if __name__ == "__main__":
    print(car_fleet(12, [10, 8, 0, 5, 3], [2, 4, 1, 1, 3]))
