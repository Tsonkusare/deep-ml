import numpy as np

def gaussian_elimination(A, b):
    """
    Solves the system Ax = b using Gaussian Elimination with
    partial pivoting.

    :param A: Coefficient matrix
    :param b: Right-hand side vector
    :return: Solution vector x
    """
    # Ensure floating-point operations and avoid modifying original inputs
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)

    # 1. Forward Elimination with Partial Pivoting
    for i in range(n):
        # Find the row with the largest absolute value in the current column (from row i downwards)
        max_row = i + np.argmax(np.abs(A[i:, i]))
        
        # Swap the current row with the max_row in both A and b
        if max_row != i:
            A[[i, max_row]] = A[[max_row, i]]
            b[[i, max_row]] = b[[max_row, i]]
            
        # Eliminate entries below the pivot A[i, i]
        for j in range(i + 1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            b[j] -= factor * b[i]

    # 2. Backward Substitution
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        # Subtract known variables from the right-hand side and divide by the diagonal pivot
        sum_ax = np.dot(A[i, i + 1:], x[i + 1:])
        x[i] = (b[i] - sum_ax) / A[i, i]

    return x
