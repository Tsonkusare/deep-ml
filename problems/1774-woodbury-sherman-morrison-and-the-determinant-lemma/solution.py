import numpy as np

def woodbury_solve(sigma_diag, X, B):
    # Sigma^-1 is diagonal, so we compute 1 / sigma_diag
    sigma_inv = 1.0 / sigma_diag
    
    # Handle 1D vs 2D array broadcasting for Sigma^-1 * X and Sigma^-1 * B
    sigma_inv_X = sigma_inv[:, None] * X
    if B.ndim == 1:
        sigma_inv_B = sigma_inv * B
    else:
        sigma_inv_B = sigma_inv[:, None] * B
        
    # Form the inner D x D matrix: I_D + X^T * Sigma^-1 * X
    D = X.shape[1]
    inner_matrix = np.eye(D) + X.T @ sigma_inv_X
    
    # Solve (I_D + X^T * Sigma^-1 * X) * Y = X^T * Sigma^-1 * B
    rhs = X.T @ sigma_inv_B
    Y = np.linalg.solve(inner_matrix, rhs)
    
    # Final result: Sigma^-1 * B - Sigma^-1 * X * Y
    return sigma_inv_B - sigma_inv_X @ Y


def sherman_morrison(A_inv, u, v):
    # Compute A^-1 * u and v^T * A^-1 in O(n^2) time
    A_inv_u = A_inv @ u
    vT_A_inv = v.T @ A_inv
    
    # Scalar denominator: 1 + v^T * A^-1 * u
    denom = 1.0 + np.dot(v, A_inv_u)
    
    if np.isclose(denom, 0.0):
        raise ValueError("Rank-one update is singular.")
        
    # Rank-one update: A^-1 - (A^-1 * u * v^T * A^-1) / denom
    return A_inv - np.outer(A_inv_u, vT_A_inv) / denom


def logdet_rank_one_update(logdet_A, A_inv, u, v):
    # Compute the scaling factor: 1 + v^T * A^-1 * u
    factor = 1.0 + np.dot(v, A_inv @ u)
    
    if factor <= 0.0:
        raise ValueError("Updated determinant is not positive.")
        
    # log|A + u*v^T| = log|A| + log(1 + v^T * A^-1 * u)
    return float(logdet_A + np.log(factor))
