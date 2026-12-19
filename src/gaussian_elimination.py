"""Gaussian elimination with partial pivoting.

I implemented this algorithm independently using basic NumPy
array operations to solve systems of linear equations.
"""

import numpy as np


def gaussian_elimination(A, B, tolerance=1e-12):
    """Solve A @ X = B using Gaussian elimination.

    Parameters
    ----------
    A : array-like
        Square coefficient matrix.
    B : array-like
        Right-hand side vector or matrix.
    tolerance : float
        Relative threshold for detecting unusable pivots.

    Returns
    -------
    numpy.ndarray
        Solution vector or solution matrix.

    Raises
    ------
    ValueError
        If the inputs have invalid dimensions or contain non-finite values.
    np.linalg.LinAlgError
        If the coefficient matrix is singular or numerically unusable.
    """

    A = np.array(A, dtype=float, copy=True)
    B = np.array(B, dtype=float, copy=True)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square two-dimensional matrix.")

    if A.shape[0] == 0:
        raise ValueError("A must not be empty.")

    if B.ndim not in (1, 2):
        raise ValueError("B must be a vector or a two-dimensional matrix.")

    if B.shape[0] != A.shape[0]:
        raise ValueError("A and B must have compatible dimensions.")

    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)):
        raise ValueError("A and B must contain only finite values.")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be a positive finite number.")

    original_B_was_vector = B.ndim == 1

    if original_B_was_vector:
        B = B.reshape(-1, 1)

    n = A.shape[0]

    # I use the matrix scale to establish a relative pivot threshold.
    matrix_scale = np.max(np.abs(A))

    if matrix_scale == 0:
        raise np.linalg.LinAlgError("The coefficient matrix is singular.")

    pivot_threshold = tolerance * matrix_scale

    # I perform forward elimination, selecting the largest available
    # absolute pivot in each column to improve numerical stability.
    for pivot_column in range(n):

        pivot_row = pivot_column + np.argmax(
            np.abs(A[pivot_column:, pivot_column])
        )

        pivot_value = A[pivot_row, pivot_column]

        if abs(pivot_value) <= pivot_threshold:
            raise np.linalg.LinAlgError(
                "The coefficient matrix is singular or numerically "
                "unusable at the current tolerance."
            )

        # I exchange rows when the largest pivot is not already
        # in the current pivot position.
        if pivot_row != pivot_column:
            A[[pivot_column, pivot_row]] = A[[pivot_row, pivot_column]]
            B[[pivot_column, pivot_row]] = B[[pivot_row, pivot_column]]

        # I eliminate the entries below the current pivot.
        for row in range(pivot_column + 1, n):

            factor = A[row, pivot_column] / A[pivot_column, pivot_column]

            A[row, pivot_column:] -= factor * A[pivot_column, pivot_column:]
            B[row, :] -= factor * B[pivot_column, :]

    # I solve the resulting upper-triangular system using back substitution.
    solution = np.zeros_like(B, dtype=float)

    for row in range(n - 1, -1, -1):

        pivot = A[row, row]

        if abs(pivot) <= pivot_threshold:
            raise np.linalg.LinAlgError(
                "A zero or numerically unusable pivot was encountered "
                "during back substitution."
            )

        remaining = A[row, row + 1:] @ solution[row + 1:, :]

        solution[row, :] = (
            B[row, :] - remaining
        ) / pivot

    if not np.all(np.isfinite(solution)):
        raise np.linalg.LinAlgError(
            "The computed solution contains non-finite values."
        )

    if original_B_was_vector:
        return solution.ravel()

    return solution
