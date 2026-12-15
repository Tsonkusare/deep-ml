def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    xy_sum = 0
    x_sq_sum = 0
    for i in range(len(xs)):
        xy_sum += xs[i] * ys[i]
        x_sq_sum += xs[i] ** 2
    return xy_sum / x_sq_sum

