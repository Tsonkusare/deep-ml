import numpy as np


def partitioned_inverse(M, k):
  E = M[:k, :k]
  F = M[:k, k:]
  G = M[k:, :k]
  H = M[k:, k:]

  # Solve for H^{-1}G and FH^{-1} without inverting the full matrix M
  H_inv_G = np.linalg.solve(H, G)
  F_H_inv = np.linalg.solve(H.T, F.T).T

  # Schur complement S = M / H = E - F H^{-1} G
  S = E - F @ H_inv_G

  # Compute the four blocks of M^{-1}
  top_left = np.linalg.inv(S)
  top_right = -top_left @ F_H_inv
  bottom_left = -H_inv_G @ top_left
  bottom_right = np.linalg.inv(H) + H_inv_G @ top_left @ F_H_inv

  return np.block([[top_left, top_right], [bottom_left, bottom_right]])


def block_slogdet(M, k):
  E = M[:k, :k]
  F = M[:k, k:]
  G = M[k:, :k]
  H = M[k:, k:]

  # Schur complement S = M / H = E - F H^{-1} G
  S = E - F @ np.linalg.solve(H, G)

  sign_S, logdet_S = np.linalg.slogdet(S)
  sign_H, logdet_H = np.linalg.slogdet(H)

  return sign_S * sign_H, logdet_S + logdet_H


def bordered_inverse(A_inv, b, c):
  b = np.asarray(b).reshape(-1)
  u = A_inv @ b  # O(n^2) matrix-vector product
  s = c - np.dot(b, u)  # Schur complement of A: c - b^T A^{-1} b

  if abs(s) < 1e-12:
    raise ValueError("Schur complement is too close to zero.")

  # Assemble the (n + 1) x (n + 1) inverse in O(n^2) time
  top_left = A_inv + np.outer(u, u) / s
  top_right = (-u / s).reshape(-1, 1)
  bottom_left = (-u / s).reshape(1, -1)
  bottom_right = np.array([[1.0 / s]])

  return np.block([[top_left, top_right], [bottom_left, bottom_right]])
