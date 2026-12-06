def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    if not forecast:
        return 0
    a = 0
    for i in range(len(forecast)):
        a += (actual[i]- forecast[i]) ** 2
    return a / len(forecast)
