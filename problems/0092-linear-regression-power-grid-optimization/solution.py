import math

PI = 3.14159

def power_grid_forecast(consumption_data):
    # 1) Subtract the daily fluctuation (10 * sin(2π * i / 10)) from each data point.
    newdata = []
    for i in range(len(consumption_data)):
        newdata.append(consumption_data[i]-(10 * math.sin(2* PI * i / 10)))
    # 2) Perform linear regression on the detrended data.
    slope = 0
    intercept = 0
    mean_x = sum(range(1, len(newdata) + 1)) / len(newdata)
    mean_y = sum(newdata) / len(newdata)
    d = 0
    for i in range(len(newdata)):
        day = i + 1
        slope += (day - mean_x)*(newdata[i]-mean_y)
    for i in range(len(newdata)):
        day = i + 1
        d += (day - mean_x) ** 2
    slope = slope/d 
    intercept = mean_y - slope * mean_x
    # 3) Predict day 15's base consumption.
    day_15 = slope * 15 + intercept
    # 4) Add the day 15 fluctuation back.
    pred_15 = day_15 + (10 * math.sin(2* PI * 15 / 10))
    # 5) Round, then add a 5% safety margin (rounded up).
    val = round(pred_15) * 1.05
    # 6) Return the final integer.
    return (int(val) + (1 if val % 1 > 0 else 0))
    