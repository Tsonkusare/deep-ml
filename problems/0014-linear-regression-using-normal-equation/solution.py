import numpy as np


def linear_regression_normal_equation(
    X: list[list[float]], y: list[float]
) -> list[float]:
  # Convert input lists to NumPy arrays
  X_arr = np.array(X)
  y_arr = np.array(y)

  # Compute X transpose
  X_T = X_arr.T

  # Apply the normal equation: theta = (X^T * X)^(-1) * X^T * y
  theta = np.linalg.inv(X_T @ X_arr) @ X_T @ y_arr

  # Round to 4 decimal places and convert back to a standard Python list
  theta = np.round(theta, 4).tolist()

  return theta
