import numpy as np

def qr_decomposition(A: list[list[float]]) -> tuple[list[list[float]], list[list[float]]]:
    """
    Perform QR decomposition using Gram-Schmidt process.
    
    Args:
        A: An m x n matrix represented as list of lists
        
    Returns:
        Tuple of (Q, R) where Q is orthogonal and R is upper triangular
    """
    A_np = np.array(A, dtype=float)
    m, n = A_np.shape
    
    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)
    
    for j in range(n):
        # Start with the j-th column of A
        v = A_np[:, j].copy()
        
        # Subtract projections onto previously computed orthonormal columns of Q
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], A_np[:, j])
            v -= R[i, j] * Q[:, i]
            
        # Compute the norm (diagonal entry of R) and normalize v to get column j of Q
        R[j, j] = np.linalg.norm(v)
        if R[j, j] > 1e-10:
            Q[:, j] = v / R[j, j]
            
    return Q.tolist(), R.tolist()
