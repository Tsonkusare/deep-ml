import numpy as np

def online_simple_regression(xs, ys):
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    
    N = len(xs)
    results = np.zeros((N, 2), dtype=np.float64)
    
    n = 0
    mean_x = 0.0
    mean_y = 0.0
    M_xx = 0.0
    M_xy = 0.0
    
    for i in range(N):
        x = xs[i]
        y = ys[i]
        
        n += 1
        dx = x - mean_x
        dy = y - mean_y
        
        mean_x += dx / n
        mean_y += dy / n
        
        dx2 = x - mean_x
        M_xx += dx * dx2
        M_xy += dy * dx2
        
        if M_xx == 0.0:
            w1 = 0.0
        else:
            w1 = M_xy / M_xx
            
        w0 = mean_y - w1 * mean_x
        
        results[i, 0] = w0
        results[i, 1] = w1
        
    return results
