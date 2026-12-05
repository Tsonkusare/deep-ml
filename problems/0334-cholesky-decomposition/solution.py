import numpy as np

def cholesky_decomposition(A):
    """
    Perform Cholesky decomposition on a symmetric positive-definite matrix.
    
    Args:
        A: A symmetric positive-definite matrix (2D list or numpy array)
        
    Returns:
        L: Lower triangular matrix such that A = L @ L.T as a 2D list,
           or -1 if decomposition is not possible
    """
    try:
        A = np.array(A, dtype=float)
    except (ValueError, TypeError):
        return -1

    # 1. Check if 2D and non-empty
    if A.ndim != 2 or A.shape[0] == 0:
        return -1

    # 2. Check if square
    n, m = A.shape
    if n != m:
        return -1

    # 3. Check if symmetric (accounting for floating-point precision)
    if not np.allclose(A, A.T, atol=1e-8):
        return -1

    # 4. Perform Cholesky decomposition using the Cholesky-Banachiewicz algorithm
    L = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1):
            sum_k = sum(L[i][k] * L[j][k] for k in range(j))
            
            if i == j:  # Diagonal elements
                val = A[i][i] - sum_k
                # Matrix is not positive-definite if val <= 0
                if val <= 1e-12:
                    return -1
                L[i][j] = np.sqrt(val)
            else:       # Off-diagonal elements
                L[i][j] = (A[i][j] - sum_k) / L[j][j]

    return L.tolist()
