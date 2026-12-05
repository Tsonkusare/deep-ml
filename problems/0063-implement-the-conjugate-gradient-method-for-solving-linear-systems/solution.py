import numpy as np

def conjugate_gradient(A, b, n, x0=None, tol=1e-8):
    """
    Solve the system Ax = b using the Conjugate Gradient method.
    
    :param A: Symmetric positive-definite matrix
    :param b: Right-hand side vector
    :param n: Maximum number of iterations
    :param x0: Initial guess for solution (default is zero vector)
    :param tol: Convergence tolerance
    :return: Solution vector x
    """
    # Ensure inputs are float arrays to prevent integer truncation
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    
    # Initialize x0 as a zero vector if not provided
    if x0 is None:
        x = np.zeros_like(b, dtype=float)
    else:
        x = np.asarray(x0, dtype=float).copy()
        
    # Initial residual r_0 = b - A x_0 and initial search direction p_0 = r_0
    r = b - A @ x
    p = r.copy()
    rs_old = np.dot(r, r)
    
    # Check if initial guess is already within tolerance
    if np.sqrt(rs_old) < tol:
        return x
        
    for _ in range(n):
        Ap = A @ p
        alpha = rs_old / np.dot(p, Ap)
        
        # Update solution and residual
        x = x + alpha * p
        r = r - alpha * Ap
        
        rs_new = np.dot(r, r)
        
        # Check convergence using the L2 norm of the residual
        if np.sqrt(rs_new) < tol:
            break
            
        # Update search direction
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new
        
    return x
