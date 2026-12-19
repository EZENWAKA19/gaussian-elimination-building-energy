"""Unit tests for my Gaussian elimination implementation."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.gaussian_elimination import gaussian_elimination


class TestGaussianElimination(unittest.TestCase):

    def test_basic_system(self):
        A = np.array([[2.0, 1.0], [1.0, 3.0]])
        expected = np.array([1.0, 2.0])
        B = A @ expected

        result = gaussian_elimination(A, B)

        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_partial_pivoting_row_exchange(self):
        A = np.array([[0.0, 2.0], [1.0, 3.0]])
        expected = np.array([1.0, 2.0])
        B = A @ expected

        result = gaussian_elimination(A, B)

        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_multiple_right_hand_sides(self):
        A = np.array([
            [3.0, 1.0],
            [1.0, 2.0]
        ])

        expected = np.array([
            [1.0, 2.0],
            [2.0, 1.0]
        ])

        B = A @ expected

        result = gaussian_elimination(A, B)

        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_three_by_three_system(self):
        A = np.array([
            [4.0, 2.0, 1.0],
            [2.0, 5.0, 2.0],
            [1.0, 2.0, 4.0]
        ])

        expected = np.array([2.0, -1.0, 3.0])
        B = A @ expected

        result = gaussian_elimination(A, B)

        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_singular_matrix_raises_error(self):
        A = np.array([
            [1.0, 2.0],
            [2.0, 4.0]
        ])

        B = np.array([3.0, 6.0])

        with self.assertRaises(np.linalg.LinAlgError):
            gaussian_elimination(A, B)

    def test_non_square_matrix_raises_error(self):
        A = np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0]
        ])

        B = np.array([1.0, 2.0])

        with self.assertRaises(ValueError):
            gaussian_elimination(A, B)

    def test_incompatible_dimensions_raise_error(self):
        A = np.eye(3)
        B = np.array([1.0, 2.0])

        with self.assertRaises(ValueError):
            gaussian_elimination(A, B)

    def test_non_finite_values_raise_error(self):
        A = np.array([
            [1.0, np.nan],
            [2.0, 3.0]
        ])

        B = np.array([1.0, 2.0])

        with self.assertRaises(ValueError):
            gaussian_elimination(A, B)


if __name__ == "__main__":
    unittest.main()
