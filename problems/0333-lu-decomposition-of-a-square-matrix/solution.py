import numpy as np

def lu_decomposition(A: list) -> tuple:
    """
    Perform LU decomposition on a square matrix using Doolittle's method.

    Args:
        A: Square matrix as a list of lists

    Returns:
        tuple: (L, U) where L is lower triangular with 1s on diagonal,
               U is upper triangular, and A = L @ U
    """
    A = np.array(A, dtype=float)
    n = A.shape[0]
    
    # Initialize L as an identity matrix (1s on diagonal) and U as zeros
    L = np.eye(n, dtype=float)
    U = np.zeros((n, n), dtype=float)
    
    for i in range(n):
        # Calculate elements of Upper Triangular matrix U (row i)
        for j in range(i, n):
            U[i, j] = A[i, j] - np.dot(L[i, :i], U[:i, j])
            
        # Calculate elements of Lower Triangular matrix L (column i)
        for j in range(i + 1, n):
            L[j, i] = (A[j, i] - np.dot(L[j, :i], U[:i, i])) / U[i, i]
            
    return (L, U)
