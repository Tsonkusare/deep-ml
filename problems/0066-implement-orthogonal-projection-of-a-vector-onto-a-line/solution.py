import numpy as np

def orthogonal_projection(v, L):
    """
    Compute the orthogonal projection of vector v onto line L.
    
    :param v: The vector to be projected
    :param L: The line vector defining the direction of projection
    :return: List representing the projection of v onto L
    """
    v_arr = np.array(v, dtype=float)
    L_arr = np.array(L, dtype=float)
    
    # Calculate the scalar multiplier: (v . L) / (L . L)
    scalar = np.dot(v_arr, L_arr) / np.dot(L_arr, L_arr)
    
    # Multiply by L and round to 3 decimal places
    projection = np.round(scalar * L_arr, 3)
    
    return projection.tolist()
