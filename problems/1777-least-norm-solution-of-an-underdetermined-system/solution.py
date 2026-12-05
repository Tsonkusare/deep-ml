import numpy as np

def min_norm_solution(A, b):
    # Right pseudo-inverse: x = A^T (A A^T)^(-1) b
    # Solve (A A^T) y = b for y, then compute x = A^T y
    y = np.linalg.solve(A @ A.T, b)
    return A.T @ y

def min_norm_via_kkt(A, b):
    m, n = A.shape
    # Stationarity: 2x + A.T @ lam = 0 and A @ x = b
    top_left = 2.0 * np.eye(n)
    bottom_right = np.zeros((m, m))
    
    KKT = np.block([
        [top_left, A.T],
        [A, bottom_right]
    ])
    rhs = np.concatenate([np.zeros(n), b])
    
    sol = np.linalg.solve(KKT, rhs)
    x = sol[:n]
    lam = sol[n:]
    return x, lam


def min_norm_from_particular(A, x_p):
    # Remove the component of x_p in null(A), which lies in row(A) = col(A^T).
    # Projection onto row(A) is: x_hat = A^T (A A^T)^(-1) (A x_p)
    # Alternatively: x_hat = x_p - proj_{null(A)}(x_p)
    y = np.linalg.solve(A @ A.T, A @ x_p)
    return A.T @ y
