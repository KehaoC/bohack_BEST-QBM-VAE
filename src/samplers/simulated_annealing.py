# -*- coding: utf-8 -*-
"""Simulated Annealing Optimizer for Ising model.

This is a drop-in replacement for kaiwu.classical.SimulatedAnnealingOptimizer.
"""

import numpy as np


class SimulatedAnnealingOptimizer:
    """Simulated Annealing optimizer for solving Ising models.

    Compatible with kaiwu SDK interface.

    Args:
        size_limit (int): Number of samples to return.
        num_sweeps (int): Number of Monte Carlo sweeps.
        beta_start (float): Initial inverse temperature.
        beta_end (float): Final inverse temperature.
    """

    def __init__(
        self,
        size_limit: int = 1,
        num_sweeps: int = 1000,
        beta_start: float = 0.1,
        beta_end: float = 10.0,
    ):
        self.size_limit = size_limit
        self.num_sweeps = num_sweeps
        self.beta_start = beta_start
        self.beta_end = beta_end

    def solve(self, ising_matrix: np.ndarray) -> np.ndarray:
        """Solve the Ising model using simulated annealing.

        Args:
            ising_matrix (np.ndarray): Ising matrix of shape (n+1, n+1).
                The last row/column contains the linear bias terms.

        Returns:
            np.ndarray: Solutions of shape (size_limit, n+1).
                Values are in {-1, 1}. Last column is auxiliary.
        """
        n = ising_matrix.shape[0] - 1  # Number of spins

        # Extract J (quadratic) and h (linear) from Ising matrix
        J = ising_matrix[:n, :n]
        h = ising_matrix[:n, -1]

        solutions = []

        for _ in range(self.size_limit):
            # Initialize random spin configuration
            spins = np.random.choice([-1, 1], size=n).astype(np.float64)

            # Temperature schedule
            betas = np.linspace(self.beta_start, self.beta_end, self.num_sweeps)

            for beta in betas:
                # One sweep: try to flip each spin
                for i in range(n):
                    # Compute energy change if we flip spin i
                    delta_E = 2 * spins[i] * (np.dot(J[i], spins) + h[i])

                    # Metropolis acceptance criterion
                    if delta_E < 0 or np.random.random() < np.exp(-beta * delta_E):
                        spins[i] *= -1

            # Append solution with auxiliary spin (always 1)
            solution = np.append(spins, 1.0)
            solutions.append(solution)

        return np.array(solutions)

    def _compute_energy(self, spins: np.ndarray, J: np.ndarray, h: np.ndarray) -> float:
        """Compute the Ising energy for a spin configuration.

        E = -sum_ij J_ij * s_i * s_j - sum_i h_i * s_i
        """
        return -0.5 * spins @ J @ spins - np.dot(h, spins)
